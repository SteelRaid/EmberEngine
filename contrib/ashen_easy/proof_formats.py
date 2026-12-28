"""FORMATS proof: one recognisable model -> all 14 native formats
-> re-import -> render each import (contact sheet) + roundtrip report.

Run: python3 contrib/ashen_easy/proof_formats.py
Outputs (contrib/ashen_easy/proof/):
  formats_contact_sheet.png   14 tiles, each rendered from the RE-IMPORTED file
  formats_roundtrip.json      machine-readable fidelity numbers
  formats_roundtrip.md        human-readable report
BVH is skeleton-only (no faces) by design: its tile renders the imported
joint hierarchy as bones. External formats (USDC/Blend) are checked
for the honest FormatUnavailable hint, never faked.
"""
import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import formats as F  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

HERE = Path(__file__).resolve().parent
PROOF = HERE / "proof"
MESH_EXTS = ["gltf", "glb", "obj", "stl", "ply", "dae", "3ds", "x3d",
             "usda", "usdz", "off", "fbx", "abc"]
ALL14 = MESH_EXTS + ["bvh"]


# ---------------------------------------------------------------- model
def _add(verts, faces, new_v, new_f):
    base = len(verts)
    verts.extend(new_v)
    faces.extend(tuple(i + base for i in f) for f in new_f)


def _cyl(r0, r1, y0, y1, seg=20):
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


def _cone(r, y0, y1, seg=20):
    v = [(r * math.cos(2 * math.pi * i / seg), y0,
          r * math.sin(2 * math.pi * i / seg)) for i in range(seg)]
    apex, cb = len(v), len(v) + 1
    v += [(0, y1, 0), (0, y0, 0)]
    f = []
    for i in range(seg):
        j = (i + 1) % seg
        f += [(i, apex, j), (cb, j, i)]
    return v, f


def _sphere(c, r, seg=16, rings=10):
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


def rocket():
    """Low-poly rocket: tapered body, nose cone, window sphere, 3 fins,
    engine bell. Distinct silhouette so a broken import is visible."""
    v, f = [], []
    _add(v, f, *_cyl(0.55, 0.42, -1.1, 0.9))          # body
    _add(v, f, *_cone(0.42, 0.9, 1.85))               # nose
    _add(v, f, *_sphere((0, 0.45, 0.48), 0.26))       # window bulge
    _add(v, f, *_cyl(0.22, 0.42, -1.55, -1.1))        # engine bell
    for k in range(3):                                # fins
        a = 2 * math.pi * k / 3 + 0.5
        _add(v, f, *_box(0.72 * math.cos(a), -0.95, 0.72 * math.sin(a),
                         0.55, 0.95, 0.09, rot_y=-a))
    m = F.Model(v, f, name="proof_rocket")
    m.normals = m.computed_normals()
    m.uvs = [((x + 1.2) / 2.4, (y + 1.6) / 3.5) for x, y, z in v]
    return m


BVH_TEXT = """HIERARCHY
ROOT Hips
{
 OFFSET 0 0 0
 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
 JOINT Spine
 {
  OFFSET 0 0.5 0
  CHANNELS 3 Zrotation Xrotation Yrotation
  JOINT Head
  {
   OFFSET 0 0.55 0
   CHANNELS 3 Zrotation Xrotation Yrotation
   End Site
   {
    OFFSET 0 0.35 0
   }
  }
  JOINT ArmL
  {
   OFFSET 0.45 0.35 0
   CHANNELS 3 Zrotation Xrotation Yrotation
   JOINT HandL
   {
    OFFSET 0.55 -0.15 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
     OFFSET 0.3 -0.05 0
    }
   }
  }
  JOINT ArmR
  {
   OFFSET -0.45 0.35 0
   CHANNELS 3 Zrotation Xrotation Yrotation
   JOINT HandR
   {
    OFFSET -0.55 -0.15 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
     OFFSET -0.3 -0.05 0
    }
   }
  }
 }
 JOINT LegL
 {
  OFFSET 0.25 -0.1 0
  CHANNELS 3 Zrotation Xrotation Yrotation
  JOINT FootL
  {
   OFFSET 0.05 -0.8 0
   CHANNELS 3 Zrotation Xrotation Yrotation
   End Site
   {
    OFFSET 0 -0.15 0.25
   }
  }
 }
 JOINT LegR
 {
  OFFSET -0.25 -0.1 0
  CHANNELS 3 Zrotation Xrotation Yrotation
  JOINT FootR
  {
   OFFSET -0.05 -0.8 0
   CHANNELS 3 Zrotation Xrotation Yrotation
   End Site
   {
    OFFSET 0 -0.15 0.25
   }
  }
 }
}
MOTION
Frames: 3
Frame Time: 0.0333333
0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 1.02 0 1 0 0 2 0 0 5 0 0 3 0 0 -5 0 0 -3 0 0 4 0 0 0 0 0 -4 0 0 0 0 0 0 0 0
0 1 0 0 0 0 -2 0 0 -5 0 0 -3 0 0 5 0 0 3 0 0 -4 0 0 0 0 0 4 0 0 0 0 0 0 0 0
"""


# ---------------------------------------------------------------- render
def _project(p, yaw=0.65, pitch=0.32):
    x, y, z = p
    cy, sy = math.cos(yaw), math.sin(yaw)
    x, z = x * cy + z * sy, -x * sy + z * cy
    cp, sp = math.cos(pitch), math.sin(pitch)
    y, z = y * cp - z * sp, y * sp + z * cp
    return x, y, z


def render_mesh(model, size=340):
    img = Image.new("RGB", (size, size), (18, 20, 28))
    d = ImageDraw.Draw(img)
    pts = [_project(p) for p in model.vertices]
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-6)
    s = (size - 40) / span
    cx, cyy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2

    def px(p):
        return (size / 2 + (p[0] - cx) * s, size / 2 - (p[1] - cyy) * s)

    light = (-0.45, 0.75, 0.65)
    tris = []
    for a, b, c in model.faces:
        pa, pb, pc = (model.vertices[i] for i in (a, b, c))
        u = [pb[i] - pa[i] for i in range(3)]
        w = [pc[i] - pa[i] for i in range(3)]
        n = (u[1]*w[2]-u[2]*w[1], u[2]*w[0]-u[0]*w[2], u[0]*w[1]-u[1]*w[0])
        ln = math.sqrt(sum(t*t for t in n)) or 1.0
        shade = abs(sum(n[i] / ln * light[i] for i in range(3)))
        depth = sum(pts[i][2] for i in (a, b, c)) / 3
        tris.append((depth, [px(pts[i]) for i in (a, b, c)], shade,
                     (pa[1] + pb[1] + pc[1]) / 3))
    for _, poly, shade, h in sorted(tris, key=lambda t: t[0]):
        # height tint: nose warm, body steel-blue, fins/bell darker
        base = (235, 130, 70) if h > 0.92 else (95, 165, 225) if h > -0.75 \
            else (70, 110, 175)
        col = tuple(int(min(255, c * (0.30 + 0.85 * shade))) for c in base)
        d.polygon(poly, fill=col, outline=(10, 12, 18))
    return img


def render_skeleton(model, size=340):
    img = Image.new("RGB", (size, size), (18, 20, 28))
    d = ImageDraw.Draw(img)
    pts = [_project(p, yaw=0.35, pitch=0.12) for p in model.vertices]
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-6)
    s = (size - 60) / span
    cx, cyy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2

    def px(p):
        return (size / 2 + (p[0] - cx) * s, size / 2 - (p[1] - cyy) * s)

    by_name = {j["name"]: i for i, j in enumerate(model.skeleton)}
    for j in model.skeleton:
        if j.get("parent") in by_name:
            d.line([px(pts[by_name[j["parent"]]]),
                    px(pts[by_name[j["name"]]])],
                   fill=(120, 210, 255), width=5)
    for i, p in enumerate(pts):
        x, y = px(p)
        r = 4 if model.skeleton[i].get("end_site") else 7
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 190, 90),
                  outline=(10, 12, 18))
    return img


def _font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


# ---------------------------------------------------------------- main
def main():
    PROOF.mkdir(exist_ok=True)
    src = rocket()
    rows, tiles = [], {}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for ext in MESH_EXTS:
            p1, p2 = td / f"rocket.{ext}", td / f"rocket2.{ext}"
            F.save_model(src, p1)
            m1 = F.load_model(p1)                 # import #1 (rendered)
            F.save_model(m1, p2)
            m2 = F.load_model(p2)                 # import #2 (stability)
            tiles[ext] = render_mesh(m1)
            lo, hi = m1.bounds()
            slo, shi = src.bounds()
            rows.append({
                "format": ext, "status": F.format_info(ext).status,
                "file_bytes": p1.stat().st_size,
                "src_vertices": src.vertex_count, "vertices": m1.vertex_count,
                "src_faces": src.face_count, "faces": m1.face_count,
                "normals": len(m1.normals), "uvs": len(m1.uvs),
                "bounds_lo": [round(v, 6) for v in lo],
                "bounds_hi": [round(v, 6) for v in hi],
                "bounds_err": max(abs(lo[i] - slo[i]) for i in range(3)) if lo else None,
                "second_roundtrip_faces": m2.face_count,
                "second_roundtrip_vertices": m2.vertex_count,
                "stable": (m2.face_count == m1.face_count
                           and m2.vertex_count == m1.vertex_count),
                "ok": m1.face_count == src.face_count and m1.vertex_count >= 8,
            })
        # BVH: skeleton source -> export -> import -> render bones
        bp = td / "walk.bvh"; bp.write_text(BVH_TEXT)
        bsrc = F.load_model(bp)
        bp2 = td / "walk2.bvh"; F.save_model(bsrc, bp2)
        b1 = F.load_model(bp2)
        tiles["bvh"] = render_skeleton(b1)
        rows.append({
            "format": "bvh", "status": F.format_info("bvh").status,
            "file_bytes": bp2.stat().st_size, "kind": b1.kind,
            "joints": b1.metadata["joint_count"],
            "channels": b1.metadata["channel_count"],
            "motion_frames": b1.motion["frames"],
            "joint_names_match": [j["name"] for j in b1.skeleton]
                                 == [j["name"] for j in bsrc.skeleton],
            "positions_match": b1.vertices == bsrc.vertices,
            "motion_match": b1.motion["data"] == bsrc.motion["data"],
            "faces": b1.face_count,
            "ok": b1.kind == "skeleton" and b1.motion["data"] == bsrc.motion["data"],
        })
        # External formats: honest hint, not faked
        external = []
        for ext in ("usdc", "blend"):
            try:
                F.save_model(src, td / f"x.{ext}")
                external.append({"format": ext, "export": "succeeded (lib present)"})
            except F.FormatUnavailable as e:
                external.append({"format": ext, "export": "FormatUnavailable",
                                 "message": str(e)})
    assert len(rows) == 14 and all(r["ok"] for r in rows), rows

    # contact sheet 4x3
    tile, label_h, pad = 340, 46, 10
    W = 4 * tile + 5 * pad
    H = 4 * (tile + label_h) + 5 * pad + 54
    sheet = Image.new("RGB", (W, H), (10, 11, 16))
    d = ImageDraw.Draw(sheet)
    d.text((pad, 12), "Ashen formats proof — same rocket re-imported from "
           "each of the 14 native formats (BVH = skeleton)", font=_font(24),
           fill=(240, 244, 255))
    for i, ext in enumerate(ALL14):
        r = next(x for x in rows if x["format"] == ext)
        col, row = i % 4, i // 4
        x = pad + col * (tile + pad)
        y = 54 + pad + row * (tile + label_h + pad)
        sheet.paste(tiles[ext], (x, y))
        if ext == "bvh":
            label = f"BVH  {r['joints']} joints {r['channels']}ch " \
                    f"{r['motion_frames']}fr"
        else:
            label = f".{ext.upper()} {r['vertices']}v {r['faces']}f " \
                    f"n={r['normals']} uv={r['uvs']}"
        d.text((x + 4, y + tile + 10), label, font=_font(17),
               fill=(200, 215, 240))
    sheet_path = PROOF / "formats_contact_sheet.png"
    sheet.save(sheet_path)

    report = {
        "source_model": {"name": src.name, "vertices": src.vertex_count,
                         "faces": src.face_count,
                         "bounds": src.bounds()},
        "native_formats_proved": 14,
        "rows": rows, "external_formats": external,
        "contact_sheet": sheet_path.name,
        "notes": [
            "Each tile rendered from the re-imported file, not the source.",
            "STL/3DS geometry-only and OFF normals-only (no UVs) are "
            "inherent format limits, shown as n=/uv= counts.",
            "BVH carries skeleton+motion only, no mesh faces.",
            "USDC/Blend need external libs; hint raised, nothing faked. "
            "FBX binary subset + Alembic Ogawa are native-basic; SDK "
            "interop unverified in this environment.",
        ],
    }
    (PROOF / "formats_roundtrip.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n")

    md = ["# Ashen formats roundtrip report (wave 4)", "",
          f"Source: `{src.name}` — {src.vertex_count} vertices, "
          f"{src.face_count} faces. Exported to each native format, "
          "re-imported, rendered (contact sheet), re-exported and "
          "re-imported again for stability.", "",
          "| format | status | bytes | verts | faces | normals | uvs | "
          "bounds err | 2nd RT stable |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["format"] == "bvh":
            md.append(f"| bvh | {r['status']} | {r['file_bytes']} | "
                      f"{r['joints']} joints | 0 (skeleton) | – | – | – | "
                      f"motion match: {r['motion_match']} |")
        else:
            md.append(f"| {r['format']} | {r['status']} | {r['file_bytes']} "
                      f"| {r['vertices']} | {r['faces']} | {r['normals']} "
                      f"| {r['uvs']} | {r['bounds_err']:.2e} | "
                      f"{r['stable']} |")
    md += ["", "External (not native, honest hint): "
           + ", ".join(f"{e['format']}={e['export']}" for e in external),
           "", "Limits: STL/3DS geometry-only; OFF normals-only; BVH "
           "skeleton-only. Contact sheet: `formats_contact_sheet.png`."]
    (PROOF / "formats_roundtrip.md").write_text("\n".join(md) + "\n")

    for r in rows:
        print(r)
    print("external:", [(e["format"], e["export"]) for e in external])
    print("wrote", sheet_path, sheet.size)


if __name__ == "__main__":
    main()
