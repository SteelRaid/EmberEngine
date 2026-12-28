"""Wave17 breadth1 isolated proofs: 12 API+TEST-no-proof rows, 3 parents.

Rows (exact CHECKLIST-FINAL names, none flipped in wave13/wave14/wave16
recounts -- checked against CHECKPOINT-WAVE13/14/16 flip lists):
  Color handling: parse color forms | mix colors | tint and shade |
    recolour override
  UV transform: uv scale offset rotation | uv matrix | flip x flip y |
    resize texture
  Curve through points / routes: curve through waypoints |
    closed loop route | route length point_at | climbing pitch
Each row gets its own labelled panel; every claim asserted numerically
from the real API before the sheet is written. No CHECKLIST edit.
Run: /tmp/ashen-venv/bin/python proof_wave17_breadth1_isolated.py
"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from ashen_easy.curves import curve_through, route  # noqa: E402
from ashen_easy.materials import (  # noqa: E402
    hex_to_rgb, material, mix_colors, parse_color, shade, tint)
from ashen_easy.textures import Texture, UVTransform  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (16, 18, 24)
PW, PH = 380, 300


def font(sz, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", sz)
    except OSError:
        return ImageFont.load_default()


def sheet(panels, title, path):
    img = Image.new("RGB", (2 * PW + 24, 2 * (PH + 34) + 48), BG)
    d = ImageDraw.Draw(img)
    d.text((12, 10), title, fill=(255, 255, 255), font=font(20, True))
    for i, (panel, cap) in enumerate(panels):
        x = 8 + (i % 2) * (PW + 8)
        y = 44 + (i // 2) * (PH + 34)
        img.paste(panel.resize((PW, PH)), (x, y))
        d.text((x + 4, y + PH + 6), cap, fill=(255, 230, 120), font=font(15))
    img.save(path)
    return str(path)


def panel(title):
    im = Image.new("RGB", (PW, PH), (28, 30, 38))
    d = ImageDraw.Draw(im)
    d.text((10, 8), title, fill=(255, 255, 255), font=font(17, True))
    return im, d


def swatch(d, box, hexcol, label):
    rgb = tuple(round(c * 255) for c in hex_to_rgb(hexcol))
    d.rectangle(box, fill=rgb, outline=(200, 200, 200), width=2)
    d.text((box[0] + 2, box[3] + 6), label, fill=(255, 255, 255), font=font(13))


# ------------------------------------------------------------------ color
def color_sheet(m):
    # 1 parse color forms: 5 input forms, exact normalised hex, bad raises
    forms = [("#ABC", "#aabbcc"), ("FF9933", "#ff9933"),
             ("saffron", "#ff9933"), ((255, 128, 0), "#ff8000"),
             ((1.0, 0.5, 0.0), "#ff8000")]
    got = [parse_color(f) for f, _ in forms]
    assert got == [e for _, e in forms], got
    bad = 0
    for b in ("#12345", "#gggggg", (1, 2), (300, 0, 0), 42):
        try:
            parse_color(b)
        except ValueError:
            bad += 1
    assert bad == 5
    p1, d = panel("parse color forms -> #rrggbb")
    for i, ((f, _), g) in enumerate(zip(forms, got)):
        x = 14 + i * 72
        swatch(d, (x, 70, x + 62, 170), g, g)
        d.text((x, 205), str(f)[:11], fill=(180, 220, 255), font=font(12))
    d.text((10, 245), "5 forms exact; 5 bad inputs raise ValueError",
           fill=(180, 255, 180), font=font(14))

    # 2 mix colors: black->white ramp exact + red/blue midpoint channels
    ts = [0.0, 0.25, 0.5, 0.75, 1.0]
    ramp = [mix_colors("#000000", "#ffffff", t) for t in ts]
    assert ramp == ["#000000", "#404040", "#808080", "#bfbfbf", "#ffffff"], ramp
    rb = mix_colors("#ff0000", "#0000ff", 0.5)
    assert rb == "#800080", rb
    p2, d = panel("mix colors (t=0 is a, t=1 is b)")
    for i, (t, c) in enumerate(zip(ts, ramp)):
        x = 14 + i * 72
        swatch(d, (x, 60, x + 62, 150), c, f"t={t:g}")
        d.text((x, 185), c, fill=(180, 220, 255), font=font(12))
    swatch(d, (110, 215, 270, 260), rb, f"red+blue 0.5 = {rb}")

    # 3 tint and shade: toward white / black, luminance monotonic, ends exact
    base = "#0ca678"
    tints = [tint(base, a) for a in (0.0, 0.5, 1.0)]
    shades = [shade(base, a) for a in (0.0, 0.5, 1.0)]
    assert tints[0] == shades[0] == base
    assert tints[-1] == "#ffffff" and shades[-1] == "#000000"
    lum = lambda c: sum(hex_to_rgb(c))  # noqa: E731
    assert lum(tints[0]) < lum(tints[1]) < lum(tints[2])
    assert lum(shades[0]) > lum(shades[1]) > lum(shades[2])
    p3, d = panel("tint and shade (base teal)")
    for i, c in enumerate(tints):
        x = 30 + i * 115
        swatch(d, (x, 55, x + 95, 130), c, f"tint {i/2:g}")
    for i, c in enumerate(shades):
        x = 30 + i * 115
        swatch(d, (x, 175, x + 95, 250), c, f"shade {i/2:g}")

    # 4 recolour override: colour+roughness change, preset untouched, bad raises
    default = material("plastic")
    recol = material("plastic", "#ff006e", roughness=0.1)
    gold = material("gold", roughness=0.15)
    assert (recol.color, recol.roughness) == ("#ff006e", 0.1)
    assert default.color == "#3a86ff" and material("plastic").color == "#3a86ff"
    assert gold.color == material("gold").color and gold.roughness == 0.15
    for kw in (dict(roughness=1.5), dict(shininess=0.5)):
        try:
            material("gold", **kw)
            raise AssertionError(kw)
        except ValueError:
            pass
    p4, d = panel("recolour override (preset untouched)")
    swatch(d, (25, 60, 155, 190), default.color,
           f"plastic {default.color}")
    d.text((25, 215), f"rough={default.roughness}", fill=(255, 255, 255),
           font=font(14))
    swatch(d, (215, 60, 345, 190), recol.color, f"recolour {recol.color}")
    d.text((215, 215), f"rough={recol.roughness} override",
           fill=(255, 230, 120), font=font(14))
    d.text((10, 255), "bad roughness/unknown override raise",
           fill=(180, 255, 180), font=font(14))

    m["color"] = {"parse_forms": got, "parse_bad_raises": bad,
                  "mix_ramp": ramp, "mix_red_blue_mid": rb,
                  "tints": tints, "shades": shades,
                  "plastic_default": default.color,
                  "plastic_recoloured": recol.color,
                  "plastic_recoloured_roughness": recol.roughness,
                  "gold_override_roughness": gold.roughness}
    return sheet([(p1, "1 parse color forms"), (p2, "2 mix colors"),
                  (p3, "3 tint and shade"), (p4, "4 recolour override")],
                 "WAVE17 BREADTH1  Color handling (isolated)",
                 PROOF / "wave17_breadth1_color.png")


# --------------------------------------------------------------------- uv
def marker_texture(size=64):
    """Gradient + white marker top-left + red marker bottom-right."""
    data = bytearray()
    for y in range(size):
        for x in range(size):
            if x < 10 and y < 10:
                data += bytes((255, 255, 255))
            elif x >= size - 10 and y >= size - 10:
                data += bytes((255, 40, 40))
            else:
                data += bytes((x * 255 // (size - 1), y * 255 // (size - 1), 140))
    return Texture(size, size, bytes(data))


def tex_img(tex):
    return Image.frombytes("RGB", (tex.width, tex.height), tex.data)


def sampled_img(tex, n=110):
    """Render through Texture.sample (real UV-transform path), v up."""
    im = Image.new("RGB", (n, n))
    px = im.load()
    for j in range(n):
        for i in range(n):
            c = tex.sample((i + 0.5) / n, 1 - (j + 0.5) / n)
            px[i, j] = tuple(round(v * 255) for v in c[:3])
    return im


def uv_sheet(m):
    tex = marker_texture()

    # 1 scale/offset/rotation: named-test values + sampled tiles differ
    uv = UVTransform(scale=(4, 2), offset=(0.25, 0))
    assert uv.apply(0.5, 0.5) == (0.75, 0.5)
    assert uv.apply(0.75, 0.5) == (1.75, 0.5)
    ru, rv = UVTransform(rotation=90).apply(1.0, 0.5)
    assert abs(ru - 0.5) < 1e-9 and abs(rv - 1.0) < 1e-9
    tiles = [("identity", tex),
             ("scale2 offset.25", tex.with_params(tiling=(2, 2),
                                                  offset=(0.25, 0))),
             ("rotation 90", tex.with_params(rotation=90))]
    imgs = [sampled_img(t) for _, t in tiles]
    assert imgs[0].tobytes() != imgs[1].tobytes() != imgs[2].tobytes()
    p1, d = panel("uv scale offset rotation (sampled)")
    for i, ((lab, _), im) in enumerate(zip(tiles, imgs)):
        x = 12 + i * 124
        p1.paste(im, (x, 50))
        d.text((x, 170), lab, fill=(255, 255, 255), font=font(13))
    d.text((10, 210), "scale(4,2)+off.25: centre->(0.75,0.5),",
           fill=(180, 220, 255), font=font(14))
    d.text((10, 235), "(0.75,0.5)->(1.75,0.5); rot90 (1,.5)->(.5,1)",
           fill=(180, 220, 255), font=font(14))

    # 2 uv matrix: homogeneous matrix == apply() on a grid, max err ~0
    t2 = UVTransform(scale=(2, 3), offset=(0.1, -0.2), rotation=30)
    mat = t2.matrix()
    max_err = 0.0
    pts = []
    for i in range(6):
        for j in range(6):
            u, v = i / 5, j / 5
            a = t2.apply(u, v)
            b = (mat[0][0] * u + mat[0][1] * v + mat[0][2],
                 mat[1][0] * u + mat[1][1] * v + mat[1][2])
            max_err = max(max_err, math.dist(a, b))
            pts.append(a)
    assert max_err < 1e-9, max_err
    p2, d = panel("uv matrix == apply() (6x6 grid)")
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    for (u, v) in pts:
        x = 60 + (u - min(xs)) / (max(xs) - min(xs)) * 260
        y = 240 - (v - min(ys)) / (max(ys) - min(ys)) * 180
        d.ellipse((x - 6, y - 6, x + 6, y + 6), outline=(120, 200, 255), width=3)
        d.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(255, 230, 80))
    d.text((10, 258), f"ring=apply dot=matrix  max err={max_err:.1e}",
           fill=(180, 255, 180), font=font(14))

    # 3 flip x / flip y: corner markers move exactly, double flip = identity
    fx, fy = tex.flip_x(), tex.flip_y()
    assert tex.pixel(0, 0) == (255, 255, 255)
    assert fx.pixel(63, 0) == (255, 255, 255) and fx.pixel(0, 63) == (255, 40, 40)
    assert fy.pixel(0, 63) == (255, 255, 255) and fy.pixel(63, 0) == (255, 40, 40)
    assert tex.flip_x().flip_y().flip_x().flip_y().data == tex.data
    p3, d = panel("flip x flip y (markers move)")
    for i, (lab, t) in enumerate([("orig", tex), ("flip_x", fx),
                                  ("flip_y", fy)]):
        x = 12 + i * 124
        p3.paste(tex_img(t).resize((110, 110), Image.NEAREST), (x, 55))
        d.text((x, 175), lab, fill=(255, 255, 255), font=font(14))
    d.text((10, 220), "white TL / red BR swap corners exactly;",
           fill=(180, 220, 255), font=font(14))
    d.text((10, 245), "flip x+y twice = byte-identical",
           fill=(180, 255, 180), font=font(14))

    # 4 resize: sizes exact, nearest corner kept, linear mean ~preserved
    small = tex.resize((16, 16), filter="nearest")
    wide = tex.resize((128, 32), filter="linear")
    assert small.size == (16, 16) and wide.size == (128, 32)
    assert small.pixel(0, 0) == tex.pixel(0, 0) == (255, 255, 255)
    mean = lambda t: tuple(sum(t.data[c::3]) / (t.width * t.height)  # noqa: E731
                           for c in range(3))
    mean_err = max(abs(a - b) for a, b in zip(mean(tex), mean(wide)))
    assert mean_err < 6, mean_err
    p4, d = panel("resize texture (64x64 base)")
    p4.paste(tex_img(tex).resize((100, 100), Image.NEAREST), (15, 55))
    d.text((15, 165), "64x64 orig", fill=(255, 255, 255), font=font(13))
    p4.paste(tex_img(small).resize((100, 100), Image.NEAREST), (140, 55))
    d.text((140, 165), "16x16 nearest", fill=(255, 255, 255), font=font(13))
    p4.paste(tex_img(wide).resize((100, 100), Image.NEAREST), (262, 55))
    d.text((262, 165), "128x32 linear", fill=(255, 255, 255), font=font(13))
    d.text((10, 215), f"corner kept; linear mean err={mean_err:.2f}/255",
           fill=(180, 255, 180), font=font(14))

    m["uv"] = {"scale_offset_centre": list(uv.apply(0.5, 0.5)),
               "scale_offset_tiled": list(uv.apply(0.75, 0.5)),
               "rotation90_of_1_half": [round(ru, 9), round(rv, 9)],
               "matrix_max_err_vs_apply": max_err,
               "flip_corners_exact": True, "double_flip_identity": True,
               "resize_small": list(small.size), "resize_wide": list(wide.size),
               "resize_linear_mean_err": round(mean_err, 3)}
    return sheet([(p1, "5 uv scale offset rotation"), (p2, "6 uv matrix"),
                  (p3, "7 flip x flip y"), (p4, "8 resize texture")],
                 "WAVE17 BREADTH1  UV transform (isolated)",
                 PROOF / "wave17_breadth1_uv.png")


# ----------------------------------------------------------------- routes
def plot(d, pts, box, color, width=4, bounds=None):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    x0, x1, y0, y1 = bounds or (min(xs), max(xs), min(ys), max(ys))
    s = min((box[2] - box[0]) / max(x1 - x0, 1e-9),
            (box[3] - box[1]) / max(y1 - y0, 1e-9))
    def tr(p):
        return (box[0] + (p[0] - x0) * s, box[3] - (p[1] - y0) * s)
    d.line([tr(p) for p in pts], fill=color, width=width)
    return tr


def route_sheet(m):
    # 1 curve through waypoints: every waypoint is a segment start/end
    wps = [(0, 0, 0), (4, 3, 1), (8, 0, 2), (12, 3, 0)]
    curves = curve_through(wps)
    assert len(curves) == 3
    for curve, wp in zip(curves, wps):
        assert curve.start == tuple(float(v) for v in wp)
    assert curves[-1].end == (12.0, 3.0, 0.0)
    gaps = [math.dist(a.end, b.start) for a, b in zip(curves, curves[1:])]
    assert gaps == [0.0, 0.0]
    p1, d = panel("curve through waypoints (XY)")
    pts = [p for c in curves for p in c.sample(33)]
    tr = plot(d, pts, (35, 55, 345, 225), (120, 200, 255), bounds=(0, 12, 0, 3.6))
    for wp in wps:
        x, y = tr(wp)
        d.ellipse((x - 8, y - 8, x + 8, y + 8), outline=(255, 230, 80), width=3)
    d.text((10, 248), "4 waypoints ringed ON curve; join gaps=0",
           fill=(255, 230, 120), font=font(14))

    # 2 closed loop: 4 segments, last end == first start, seam gap 0
    loop_wps = [(0, 0), (4, 0), (4, 4), (0, 4)]
    loop = curve_through(loop_wps, closed=True)
    assert len(loop) == 4 and loop[-1].end == (0.0, 0.0, 0.0) == loop[0].start
    seam = math.dist(loop[-1].end, loop[0].start)
    assert seam == 0.0
    p2, d = panel("closed loop route (XY)")
    pts = [p for c in loop for p in c.sample(33)]
    tr = plot(d, pts, (80, 50, 300, 240), (140, 255, 170), bounds=(-0.6, 4.6, -0.6, 4.6))
    for wp in loop_wps:
        x, y = tr((wp[0], wp[1], 0))
        d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(255, 120, 120))
    x, y = tr((0, 0, 0))
    d.ellipse((x - 12, y - 12, x + 12, y + 12), outline=(255, 230, 80), width=3)
    d.text((10, 258), "4 segments; seam (ring) gap=0.0",
           fill=(255, 230, 120), font=font(14))

    # 3 route length / point_at: 3-4-5 triangle, midpoint, clamp past end
    r = route([(0, 0), (3, 4)])
    assert abs(r.length - 5.0) < 1e-9
    assert r.point_at(0) == (0.0, 0.0, 0.0)
    assert r.point_at(2.5) == (1.5, 2.0, 0.0)
    assert r.point_at(99) == (3.0, 4.0, 0.0)  # clamped
    seg = r.segments()[0]
    assert abs(seg["yaw_degrees"] - math.degrees(math.atan2(4, 3))) < 1e-9
    p3, d = panel("route length point_at (3-4-5)")
    tr = plot(d, [(0, 0), (3, 4)], (70, 55, 310, 235), (120, 200, 255),
              bounds=(0, 3, 0, 4))
    for dist, lab in ((0, "0m"), (2.5, "2.5m"), (5, "5m=end")):
        x, y = tr(r.point_at(dist))
        d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(255, 230, 80))
        d.text((x + 10, y - 8), lab, fill=(255, 255, 255), font=font(14))
    d.text((10, 255), f"length={r.length:g} yaw={seg['yaw_degrees']:.2f} "
           "point_at(99) clamps", fill=(180, 255, 180), font=font(14))

    # 4 climbing pitch: vertical leg pitch 90, flat leg pitch 0 (XZ side view)
    climb = route([(0, 0, 0), (0, 0, 5), (5, 0, 5)])
    segs = climb.segments()
    assert abs(segs[0]["pitch_degrees"] - 90.0) < 1e-9
    assert abs(segs[1]["pitch_degrees"]) < 1e-9
    assert abs(segs[1]["yaw_degrees"]) < 1e-9
    assert climb.direction_at(0)[2] > 0.999999
    assert climb.direction_at(7.5)[0] > 0.999999
    p4, d = panel("climbing pitch (XZ side view)")
    tr = plot(d, [(p[0], p[2]) for p in climb.points], (70, 55, 310, 235),
              (255, 150, 80), bounds=(0, 5, 0, 5))
    for p in climb.points:
        x, y = tr((p[0], p[2]))
        d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(255, 255, 255))
    d.text((85, 140), "pitch 90", fill=(255, 230, 120), font=font(15))
    d.text((150, 68), "pitch 0, yaw 0", fill=(255, 230, 120), font=font(15))
    d.text((10, 255), "direction_at: +Z climbing, +X on top",
           fill=(180, 255, 180), font=font(14))

    m["routes"] = {"waypoint_segments": len(curves), "join_gaps": gaps,
                   "closed_segments": len(loop), "closed_seam_gap": seam,
                   "route_length": r.length,
                   "point_at_2p5": list(r.point_at(2.5)),
                   "point_at_99_clamped": list(r.point_at(99)),
                   "yaw_degrees": round(seg["yaw_degrees"], 4),
                   "climb_pitches": [s["pitch_degrees"] for s in segs]}
    return sheet([(p1, "9 curve through waypoints"), (p2, "10 closed loop route"),
                  (p3, "11 route length point_at"), (p4, "12 climbing pitch")],
                 "WAVE17 BREADTH1  Curve through points / routes (isolated)",
                 PROOF / "wave17_breadth1_routes.png")


ROWS = [
    ("Color handling", "parse color forms", "parse_color", "test_parse_color_forms"),
    ("Color handling", "mix colors", "mix_colors", "test_mix_tint_shade"),
    ("Color handling", "tint and shade", "tint/shade", "test_mix_tint_shade"),
    ("Color handling", "recolour override", "material", "test_recolour_and_overrides"),
    ("UV transform", "uv scale offset rotation", "UVTransform.apply",
     "test_uv_transform_math_and_matrix"),
    ("UV transform", "uv matrix", "UVTransform.matrix",
     "test_uv_transform_math_and_matrix"),
    ("UV transform", "flip x flip y", "Texture.flip_x/flip_y",
     "test_loader_options_flip_channels_resize_space"),
    ("UV transform", "resize texture", "Texture.resize",
     "test_loader_options_flip_channels_resize_space"),
    ("Curve through points / routes", "curve through waypoints", "curve_through",
     "test_curve_through_passes_through_waypoints"),
    ("Curve through points / routes", "closed loop route", "curve_through(closed=True)",
     "test_curve_through_closed_loops"),
    ("Curve through points / routes", "route length point_at", "RouteLine.point_at",
     "test_straight_route_length_point_at_segments"),
    ("Curve through points / routes", "climbing pitch", "RouteLine.segments",
     "test_climbing_segment_pitch_and_direction"),
]


def main():
    t0 = time.time()
    PROOF.mkdir(exist_ok=True)
    m = {}
    files = {"color": color_sheet(m), "uv": uv_sheet(m),
             "routes": route_sheet(m)}
    imgs = [Image.open(files[k]) for k in ("color", "uv", "routes")]
    w = 900
    scaled = [im.resize((w, int(im.height * w / im.width))) for im in imgs]
    contact = Image.new("RGB", (w, sum(i.height for i in scaled)), BG)
    y = 0
    for im in scaled:
        contact.paste(im, (0, y)); y += im.height
    contact_path = PROOF / "wave17_breadth1_contact.png"
    contact.save(contact_path)
    files["contact"] = str(contact_path)
    out = {
        "wave": "wave17_breadth1",
        "rows_candidate_flip": [
            {"parent": p, "row": r, "api": a, "named_test": t,
             "prior_status": "API+TEST, NO INSPECTED PROOF",
             "not_flipped_wave13_14_16": True}
            for p, r, a, t in ROWS],
        "row_count": len(ROWS),
        "metrics": m, "files": files,
        "checks_all_true": True,
        "seconds": round(time.time() - t0, 2),
        "note": "Candidates only; CHECKLIST-FINAL not edited. Recount decides.",
    }
    (PROOF / "wave17_breadth1.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
