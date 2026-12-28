"""Wave22 breadth10 isolated proofs: curves / routes / profiles / text spec.

12 frozen rows, all API+TEST, NO INSPECTED PROOF in CHECKLIST-FINAL
area 7 (Curves & 3D Text) at breadth 457; none flipped in wave20
breadth1/2 or wave21 breadth1-8 (row names checked absent from every
proof/*breadth*.json), so no double count with wave21. Closes Bezier
curves, Curve through points / routes, Profile extrusion and 3D text
to 6/6 DONE if flipped; ribbon/tube 1->4/6, MeshData 2->4/6.
Each panel draws the real curves.py output, asserts numerically first.
Existing API only (curves.py), no shared file edited.
CHECKLIST-FINAL NOT edited. Local only, freeze 07:40 IST.
Writes proof/wave22_breadth10_*.png (12 + contact) + JSON.
Run: python3 proof_wave22_breadth10_isolated.py
"""
import json
import math
import sys
import textwrap
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw  # noqa: E402

from ashen_easy import curves as cv  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (16, 18, 24)
WHITE, GREY = (240, 240, 240), (150, 155, 165)
CYAN, AMBER, GREEN, PINK = (80, 200, 255), (255, 200, 80), (110, 230, 140), (255, 110, 160)
W, H = 960, 540
IST = timezone(timedelta(hours=5, minutes=30))


def canvas(title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((18, 12), title, fill=WHITE)
    d.text((18, 32), subtitle, fill=GREY)
    return img, d


def save(img, slug):
    img.save(PROOF / f"wave22_breadth10_{slug}.png")
    return f"wave22_breadth10_{slug}.png"


def lines(d, x, y, texts, col=WHITE, step=28):
    for i, t in enumerate(texts):
        d.text((x, y + i * step), str(t), fill=col)


def project(points, box, axes=(0, 1)):
    """Map 3D points into a pixel box using two axes (y flipped)."""
    xs = [p[axes[0]] for p in points]
    ys = [p[axes[1]] for p in points]
    x0, y0, x1, y1 = box
    sx = (x1 - x0) / max(max(xs) - min(xs), 1e-9)
    sy = (y1 - y0) / max(max(ys) - min(ys), 1e-9)
    s = min(sx, sy)
    return [(x0 + (p[axes[0]] - min(xs)) * s,
             y1 - (p[axes[1]] - min(ys)) * s) for p in points]


def wire(d, mesh, box, axes, col=CYAN):
    pts = project(list(mesh.vertices), box, axes)
    for f in mesh.faces:
        d.line([pts[f[0]], pts[f[1]], pts[f[2]], pts[f[0]]], fill=col)


def p01_sample_counts(m):
    ctrl = [(0, 0), (1, 2), (2, 0)]
    counts = {n: cv.bezier_points(ctrl, count=n) for n in (2, 5, 33)}
    for n, pts in counts.items():
        assert len(pts) == n
        assert pts[0] == (0.0, 0.0, 0.0) and pts[-1] == (2.0, 0.0, 0.0)
    assert counts[5][2] == (1.0, 1.0, 0.0)  # quadratic midpoint exact
    try:
        cv.bezier_points(ctrl, count=1)
        raise AssertionError("count=1 accepted")
    except cv.CurveError as e:
        err = str(e)
    img, d = canvas("01 BEZIER: sample counts",
                    "bezier_points count=2/5/33 exact, endpoints pinned")
    dense = project(counts[33], (80, 90, 880, 380), axes=(0, 1))
    d.line(dense, fill=CYAN, width=3)
    for (x, y) in project(counts[5], (80, 90, 880, 380), axes=(0, 1)):
        d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=AMBER)
    lines(d, 80, 420, ["count 2 -> 2 pts, 5 -> 5 pts (amber), 33 -> 33 pts",
                       f"midpoint of 5: {counts[5][2]} exact",
                       f"count=1 refused: {err}"], GREEN)
    m["metrics"] = {"counts": [2, 5, 33], "midpoint": list(counts[5][2]),
                    "count1_error": err}
    return save(img, "01_sample_counts")


def p02_duplicates(m):
    raw = [(0, 0), (0, 0), (5, 0), (5, 0)]
    r = cv.route(raw)
    assert list(r.points) == [(0.0, 0.0, 0.0), (5.0, 0.0, 0.0)]
    assert r.length == 5.0
    msgs = []
    for bad in ([(1, 1), (1, 1)], [(0, 0), (1, 0)]):
        try:
            cv.route(bad, closed=len(bad) == 2 and bad[0] == (0, 0))
            raise AssertionError("too-few route accepted")
        except cv.CurveError as e:
            msgs.append(str(e))
    assert all("distinct points" in s for s in msgs)
    img, d = canvas("02 ROUTES: duplicate points dropped",
                    "4 raw waypoints with repeats -> 2 kept, length 5")
    for i, p in enumerate(raw):
        x = 120 + i * 200
        d.ellipse([x - 14, 150, x + 14, 178], outline=AMBER, width=3)
        d.text((x - 22, 195), str(p), fill=AMBER)
    d.line([120, 300, 720, 300], fill=CYAN, width=4)
    for x, lab in ((120, "(0,0,0) kept"), (720, "(5,0,0) kept")):
        d.ellipse([x - 10, 290, x + 10, 310], fill=GREEN)
        d.text((x - 40, 325), lab, fill=GREEN)
    lines(d, 80, 400, [f"kept {len(r.points)} points, length {r.length}",
                       msgs[0]], GREEN)
    m["metrics"] = {"raw": 4, "kept": len(r.points), "length": r.length,
                    "too_few_error": msgs[0]}
    return save(img, "02_duplicate_points_dropped")


def p03_ribbon(m):
    ribbon = cv.route([(0, 0), (10, 0)]).ribbon(width=3, lift=0.02)
    lo, hi = ribbon.bounds()
    assert (lo[1], hi[1], lo[2]) == (-1.5, 1.5, 0.02)
    assert ribbon.face_count == 2 and ribbon.vertex_count == 4
    assert all(n[2] > 0.99 for n in ribbon.flat_normals())
    img, d = canvas("03 RIBBON/TUBE: ribbon flat top sized",
                    "route 0->10, width 3, lift 0.02: top-down footprint")
    wire(d, ribbon, (80, 110, 880, 350), axes=(0, 1))
    d.line([80, 230, 880, 230], fill=AMBER, width=3)
    lines(d, 80, 400, [f"bounds y {lo[1]}..{hi[1]} (width 3), z {lo[2]}",
                       f"{ribbon.vertex_count} verts, {ribbon.face_count} faces, "
                       "normals +Z (flat top)"], GREEN)
    m["metrics"] = {"bounds_lo": list(lo), "bounds_hi": list(hi),
                    "faces": ribbon.face_count}
    return save(img, "03_ribbon_flat_top_sized")


def p04_tube_volume(m):
    tube = cv.route([(0, 0, 1), (10, 0, 1)]).tube(radius=0.5, sides=32)
    expected = math.pi * 0.25 * 10
    vol = tube.signed_volume()
    assert abs(vol - expected) < 0.02 * expected and vol > 0
    lo, hi = tube.bounds()
    assert abs(lo[2] - 0.5) < 0.01 and abs(hi[2] - 1.5) < 0.01
    img, d = canvas("04 RIBBON/TUBE: tube volume cylinder",
                    "radius 0.5, length 10, 32 sides vs pi*r^2*L")
    d.rectangle([80, 150, 640, 310], outline=CYAN, width=3)
    d.ellipse([700, 150, 860, 310], outline=AMBER, width=3)
    d.line([700, 230, 780, 230], fill=AMBER, width=3)
    d.text((720, 200), "r=0.5", fill=AMBER)
    lines(d, 80, 380, [f"signed volume {vol:.4f} vs cylinder {expected:.4f} "
                       f"({100 * vol / expected:.2f}%)",
                       f"z bounds {lo[2]:.3f}..{hi[2]:.3f}, "
                       f"{tube.face_count} faces, outward winding"], GREEN)
    m["metrics"] = {"volume": round(vol, 4), "cylinder": round(expected, 4),
                    "ratio": round(vol / expected, 4),
                    "faces": tube.face_count}
    return save(img, "04_tube_volume_cylinder")


def p05_closed_wrap(m):
    r = cv.route([(0, 0), (4, 0), (4, 4), (0, 4)], closed=True)
    ribbon = r.ribbon(width=1)
    tube = r.tube(radius=0.2, sides=6)
    assert r.length == 16.0 and ribbon.face_count == 8
    lo, hi = tube.bounds()
    assert lo[0] < 0.0 and hi[0] > 4.0  # bulges past the corner line
    img, d = canvas("05 RIBBON/TUBE: closed ribbon tube wrap",
                    "4x4 closed loop: ribbon wraps seam, tube bulges corners")
    wire(d, ribbon, (90, 90, 470, 410), axes=(0, 1))
    wire(d, tube, (540, 90, 880, 410), axes=(0, 1), col=PINK)
    d.text((90, 425), "closed ribbon, 8 faces", fill=CYAN)
    d.text((540, 425), "closed tube, top-down", fill=PINK)
    lines(d, 80, 465, [f"loop length {r.length}, tube x bounds "
                       f"{lo[0]:.3f}..{hi[0]:.3f} (past 0..4 corners)"], GREEN)
    m["metrics"] = {"loop_length": r.length, "ribbon_faces": 8,
                    "tube_x_bounds": [round(lo[0], 3), round(hi[0], 3)]}
    return save(img, "05_closed_ribbon_tube_wrap")


def p06_sweep_slab(m):
    slab = cv.sweep_profile(cv.rectangle_profile(3, 0.1),
                            [(0, 0, 0), (10, 0, 0)])
    lo, hi = slab.bounds()
    assert abs(slab.signed_volume() - 3.0) < 1e-9
    assert abs(lo[1] + 1.5) < 1e-9 and abs(hi[2] - 0.1) < 1e-9
    assert (lo[0], hi[0]) == (0.0, 10.0)
    img, d = canvas("06 PROFILE: sweep rectangle slab",
                    "3 x 0.1 profile swept 10 along +X = road slab")
    wire(d, slab, (80, 120, 880, 330), axes=(0, 1))
    lines(d, 80, 400, [f"volume {slab.signed_volume()} = 3*0.1*10 exact",
                       f"bounds x {lo[0]}..{hi[0]}, y {lo[1]}..{hi[1]}, "
                       f"z {lo[2]}..{hi[2]}"], GREEN)
    m["metrics"] = {"volume": slab.signed_volume(), "bounds_lo": list(lo),
                    "bounds_hi": list(hi), "faces": slab.face_count}
    return save(img, "06_sweep_rectangle_slab")


def p07_bad_profile(m):
    cases = [("bow-tie", lambda: cv.extrude_profile(
                  [(0, 0), (2, 2), (2, 0), (0, 2)], depth=1), "crosses itself"),
             ("collinear", lambda: cv.extrude_profile(
                  [(0, 0), (1, 0), (2, 0)], depth=1), "zero area"),
             ("too few", lambda: cv.extrude_profile(
                  [(0, 0), (1, 1)], depth=1), "at least 3"),
             ("depth 0", lambda: cv.extrude_profile(
                  cv.rectangle_profile(1, 1), depth=0), "depth")]
    msgs = []
    for name, fn, needle in cases:
        try:
            fn()
            raise AssertionError(f"{name} accepted")
        except cv.CurveError as e:
            assert needle in str(e), (name, e)
            msgs.append(f"{name}: {e}")
    img, d = canvas("07 PROFILE: bad profile fix error",
                    "every bad outline refused with the fix in the message")
    d.line([(90, 110), (290, 310), (290, 110), (90, 310), (90, 110)],
           fill=PINK, width=3)
    d.text((90, 330), "bow-tie outline", fill=PINK)
    y = 110
    for msg in msgs:
        for line in textwrap.wrap(msg, 58):
            d.text((350, y), line, fill=AMBER)
            y += 24
        y += 14
    m["metrics"] = {"rejected": [c[0] for c in cases], "errors": msgs}
    return save(img, "07_bad_profile_fix_error")


def p08_text_placeholder(m):
    spec = cv.text_3d("ASHEN", size=2, depth=0.4)
    slab = spec.placeholder_mesh()
    assert spec.is_placeholder and spec.status == "placeholder"
    assert any("not modelled" in w for w in spec.warnings())
    assert slab.name == "text-3d-placeholder"
    assert abs(slab.signed_volume() - 7.2 * 2 * 0.4) < 1e-9
    img, d = canvas("08 3D TEXT: text spec placeholder",
                    "spec is honest: bounding slab only, glyphs NOT modelled")
    wire(d, slab, (110, 110, 850, 340), axes=(0, 2), col=AMBER)
    d.text((330, 210), "ASHEN  (slab, not letters)", fill=AMBER)
    lines(d, 80, 400, [f"is_placeholder={spec.is_placeholder} "
                       f"status={spec.status!r}",
                       spec.warnings()[0],
                       f"slab volume {slab.signed_volume():.2f} = 7.2*2*0.4"],
          GREEN)
    m["metrics"] = {"is_placeholder": True, "status": spec.status,
                    "warning": spec.warnings()[0],
                    "slab_volume": round(slab.signed_volume(), 4)}
    return save(img, "08_text_spec_placeholder")


def p09_alignment(m):
    left = cv.text_3d("HI", size=1, align="left", at=(10, 0, 3))
    right = cv.text_3d("HI", size=1, align="right", at=(10, 0, 3))
    center = cv.text_3d("HI", size=1, align="center", at=(10, 0, 3))
    assert left.bounds()[0][0] == 10.0 and left.bounds()[0][2] == 3.0
    assert right.bounds()[1][0] == 10.0
    assert abs((center.bounds()[0][0] + center.bounds()[1][0]) / 2 - 10) < 1e-9
    try:
        cv.text_3d("HI", align="centre")
        raise AssertionError("align=centre accepted")
    except cv.CurveError as e:
        err = str(e)
    assert "center" in err
    img, d = canvas("09 3D TEXT: alignment anchor",
                    "anchor x=10: left starts there, right ends there")
    for i, (name, spec) in enumerate((("left", left), ("center", center),
                                      ("right", right))):
        lo, hi = spec.bounds()
        x0 = 480 + (lo[0] - 10) * 220
        x1 = 480 + (hi[0] - 10) * 220
        y = 130 + i * 80
        d.rectangle([x0, y, x1, y + 44], outline=CYAN, width=3)
        d.text((90, y + 12), name, fill=WHITE)
    d.line([480, 110, 480, 390], fill=PINK, width=3)
    d.text((492, 110), "anchor x=10", fill=PINK)
    lines(d, 80, 430, [f"left lo.x={left.bounds()[0][0]}, "
                       f"right hi.x={right.bounds()[1][0]}, base z=3",
                       f"bad align refused: {err}"], GREEN)
    m["metrics"] = {"left_lo_x": left.bounds()[0][0],
                    "right_hi_x": right.bounds()[1][0],
                    "bad_align_error": err}
    return save(img, "09_alignment_anchor")


def p10_multiline(m):
    spec = cv.text_3d("AB\nCDEFG", size=1, line_spacing=1.5,
                      letter_spacing=0.1)
    slab = spec.placeholder_mesh()
    assert spec.lines == ["AB", "CDEFG"]
    assert abs(spec.estimated_height - 2.5) < 1e-9
    assert abs(spec.estimated_width - 4.0) < 1e-9
    assert slab.vertex_count == 16 and abs(slab.bounds()[1][2] - 2.5) < 1e-9
    img, d = canvas("10 3D TEXT: multiline spacing",
                    "2 lines, line_spacing 1.5, letter_spacing 0.1")
    wire(d, slab, (230, 90, 730, 400), axes=(0, 2), col=AMBER)
    lines(d, 80, 440, [f"lines {spec.lines}, height {spec.estimated_height}, "
                       f"widest line {spec.estimated_width}",
                       f"one slab per line: {slab.vertex_count} verts, "
                       f"top z {slab.bounds()[1][2]}"], GREEN)
    m["metrics"] = {"lines": spec.lines, "height": spec.estimated_height,
                    "width": spec.estimated_width,
                    "slab_vertices": slab.vertex_count}
    return save(img, "10_multiline_spacing")


def p11_mesh_dict(m):
    msgs = []
    for verts, faces in ((((0, 0, 0), (1, 0, 0), (0, 1, 0)), ((0, 1, 7),)),
                         (((0, 0, 0), (1, 0, 0), (2, 0, 0)), ((0, 1, 2),))):
        try:
            cv.MeshData(verts, faces)
            raise AssertionError("bad MeshData accepted")
        except cv.CurveError as e:
            msgs.append(str(e))
    assert "zero-based" in msgs[0] and "degenerate" in msgs[1]
    mesh = cv.extrude_profile(cv.rectangle_profile(1, 1), depth=1)
    data = mesh.to_dict()
    json.dumps(data)
    assert len(data["vertices"]) == 8 and len(data["faces"]) == 12
    img, d = canvas("11 MESHDATA: mesh validation dict",
                    "bad index + degenerate face refused; to_dict is JSON")
    wire(d, mesh, (90, 100, 430, 400), axes=(0, 2))
    y = 110
    for msg in msgs:
        for line in textwrap.wrap(msg, 52):
            d.text((480, y), line, fill=PINK)
            y += 24
        y += 16
    lines(d, 480, y + 10, [f"to_dict: {len(data['vertices'])} vertices, "
                           f"{len(data['faces'])} faces",
                           "json.dumps(data) ok"], GREEN)
    m["metrics"] = {"errors": msgs, "dict_vertices": 8, "dict_faces": 12}
    return save(img, "11_mesh_validation_dict")


def p12_flat_normals(m):
    profile = [(0, 0), (3, 0), (3, 1), (1, 1), (1, 3), (0, 3)]  # L, area 5
    mesh = cv.extrude_profile(profile, depth=2)
    normals = mesh.flat_normals()
    assert len(normals) == mesh.face_count
    assert all(abs(math.sqrt(sum(v * v for v in n)) - 1) < 1e-9
               for n in normals)
    assert (0.0, -1.0, 0.0) in normals and (0.0, 1.0, 0.0) in normals
    ribbon = cv.route([(0, 0), (10, 0)]).ribbon(width=3)
    assert all(n == (0.0, 0.0, 1.0) for n in ribbon.flat_normals())
    img, d = canvas("12 MESHDATA: flat normals",
                    "one unit normal per face, following winding")
    pts = project([(x, 0, z) for x, z in profile], (110, 100, 470, 420),
                  axes=(0, 2))
    d.line(pts + [pts[0]], fill=CYAN, width=3)
    d.text((110, 435), "L profile (extruded depth 2)", fill=CYAN)
    lines(d, 540, 130, [f"{len(normals)} normals = {mesh.face_count} faces",
                        "all unit length",
                        "caps exactly (0,-1,0) and (0,1,0)",
                        "ribbon normals exactly (0,0,1)",
                        f"L volume {mesh.signed_volume()} = area 5 * depth 2"],
          GREEN, step=36)
    m["metrics"] = {"normals": len(normals), "faces": mesh.face_count,
                    "cap_normals": [[0, -1, 0], [0, 1, 0]],
                    "volume": mesh.signed_volume()}
    return save(img, "12_flat_normals")


ROWS = [
    ("Bezier curves", "sample counts", "5/6 -> 6/6 DONE",
     "test_wave22_sample_counts", p01_sample_counts),
    ("Curve through points / routes", "duplicate points dropped",
     "5/6 -> 6/6 DONE", "test_wave22_duplicate_points_dropped",
     p02_duplicates),
    ("Curve to mesh ribbon/tube", "ribbon flat top sized", "1/6 -> 2/6",
     "test_wave22_ribbon_flat_top_sized", p03_ribbon),
    ("Curve to mesh ribbon/tube", "tube volume cylinder", "2/6 -> 3/6",
     "test_wave22_tube_volume_cylinder", p04_tube_volume),
    ("Curve to mesh ribbon/tube", "closed ribbon tube wrap", "3/6 -> 4/6",
     "test_wave22_closed_ribbon_tube_wrap", p05_closed_wrap),
    ("Profile extrusion", "sweep rectangle slab", "4/6 -> 5/6",
     "test_wave22_sweep_rectangle_slab", p06_sweep_slab),
    ("Profile extrusion", "bad profile fix error", "5/6 -> 6/6 DONE",
     "test_wave22_bad_profile_fix_error", p07_bad_profile),
    ("3D text", "text spec placeholder", "3/6 -> 4/6",
     "test_wave22_text_spec_placeholder", p08_text_placeholder),
    ("3D text", "alignment anchor", "4/6 -> 5/6",
     "test_wave22_alignment_anchor", p09_alignment),
    ("3D text", "multiline spacing", "5/6 -> 6/6 DONE",
     "test_wave22_multiline_spacing", p10_multiline),
    ("MeshData from curves", "mesh validation dict", "2/6 -> 3/6",
     "test_wave22_mesh_validation_dict", p11_mesh_dict),
    ("MeshData from curves", "flat normals", "3/6 -> 4/6",
     "test_wave22_flat_normals", p12_flat_normals),
]


def main():
    t0 = time.time()
    PROOF.mkdir(parents=True, exist_ok=True)
    rows, panels = [], []
    for parent, sub, tally, test, fn in ROWS:
        m = {}
        png = fn(m)
        panels.append(png)
        rows.append({"parent": parent, "sub_feature": sub,
                     "checklist_status_before":
                     "API+TEST, NO INSPECTED PROOF",
                     "parent_tally_if_flipped": tally,
                     "named_test": test, "metrics": m["metrics"],
                     "proof_png": png})
        print("ok", png)
    contact = Image.new("RGB", (W * 3 // 2, H * 2), BG)
    for i, png in enumerate(panels):
        contact.paste(Image.open(PROOF / png).resize((W // 2, H // 2)),
                      ((i % 3) * W // 2, (i // 3) * H // 2))
    contact.save(PROOF / "wave22_breadth10_contact.png")
    out = {"wave": "wave22_breadth10", "baseline_breadth": "577/1038",
           "baseline_note": "481 after wave20 + 96 wave21 breadth1-8; "
                            "wave22 breadth9 not counted here",
           "excluded": "all wave21 breadth1-8 rows and every earlier "
                       "breadth flip; row names absent from "
                       "proof/*breadth*.json",
           "rows": rows, "row_count": 12, "checks_all_true": True,
           "contact_png": "wave22_breadth10_contact.png",
           "checklist_final_edited": False,
           "generated_ist": datetime.now(IST).isoformat(timespec="seconds"),
           "freeze_ist": "07:40", "seconds": round(time.time() - t0, 2),
           "note": "CHECKLIST-FINAL not edited; existing API only, "
                   "no shared file edited"}
    (PROOF / "wave22_breadth10.json").write_text(
        json.dumps(out, indent=2) + "\n")
    print("contact + json ok", out["seconds"], "s")


if __name__ == "__main__":
    main()
