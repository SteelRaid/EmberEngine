"""Wave18 breadth1 isolated proofs: 12 API+TEST-no-proof rows, 3 parents.

Rows (exact CHECKLIST-FINAL names, none flipped in wave13/wave14/wave16/
wave17 recounts -- checked against CHECKPOINT-WAVE13/14/16/17 flip lists):
  Object placement: position at xyz | base sits on ground |
    stack on top | row grid circle layouts
  Color spaces: srgb linear roundtrip | role color spaces |
    convert color space | average material color
  Profile extrusion: rectangle extrusion volume | concave L profile |
    circle profile disc | sweep along route
Each row gets its own labelled panel; every claim asserted numerically
from the real API before the sheet is written. No CHECKLIST edit.
Run: /tmp/ashen-venv/bin/python proof_wave18_breadth1_isolated.py
"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from ashen_easy.curves import (  # noqa: E402
    circle_profile, extrude_profile, rectangle_profile, route, sweep_profile)
from ashen_easy.scene_easy import EasyError, EasyScene, make_scene  # noqa: E402
from ashen_easy.textures import (  # noqa: E402
    TextureError, checker, color_space_for_role, linear_to_srgb, solid,
    srgb_to_linear)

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


def pos(obj):
    return tuple(float(v) for v in obj.position)


def mesh_bounds(obj):
    """World bounds from the real core mesh positions + instance position."""
    pts = obj.mesh.positions
    lo = tuple(float(pts[:, i].min()) + pos(obj)[i] for i in range(3))
    hi = tuple(float(pts[:, i].max()) + pos(obj)[i] for i in range(3))
    return lo, hi


# -------------------------------------------------------------- placement
def placement_sheet(m):
    # 1 position at xyz: exact instance positions, bad 2-tuple raises w/ fix
    items = [{"shape": "box", "size": [2, 2, 1], "at": [3, -2, 1.5]},
             {"shape": "sphere", "radius": 0.5, "at": [-2, 1, 0]},
             {"shape": "cone", "height": 1, "at": [0, 3, 2]}]
    scene, _ = make_scene(items, ground=None)
    got = [pos(o) for o in scene.objects]
    assert got == [(3.0, -2.0, 1.5), (-2.0, 1.0, 0.0), (0.0, 3.0, 2.0)], got
    try:
        make_scene([{"shape": "box", "at": [0, 0]}])
        raise AssertionError("bad at accepted")
    except EasyError as e:
        assert "three" in str(e) and "at=(0, 0, 0)" in str(e), e
    p1, d = panel("position at xyz (top view XY, z labelled)")
    d.rectangle((45, 45, 335, 235), outline=(90, 100, 120), width=2)
    d.line((190, 45, 190, 235), fill=(60, 70, 90))
    d.line((45, 140, 335, 140), fill=(60, 70, 90))
    for (x, y, z), col, lab in zip(got, [(255, 150, 80), (120, 200, 255),
                                         (140, 255, 170)],
                                   ["box", "sphere", "cone"]):
        px, py = 190 + x * 38, 140 - y * 28
        d.ellipse((px - 13, py - 13, px + 13, py + 13), fill=col)
        d.text((px + 16 if px < 260 else px - 118, py - 8), f"{lab} ({x:g},{y:g},{z:g})",
               fill=(255, 255, 255), font=font(13))
    d.text((10, 248), "positions exact; at=[0,0] raises + fix shown",
           fill=(180, 255, 180), font=font(14))

    # 2 base sits on ground: real mesh min-z + position z == 0 for 4 shapes
    shapes = [("box", dict(size=(1.4, 1.4, 1.0))),
              ("sphere", dict(radius=0.6)),
              ("cylinder", dict(radius=0.5, height=1.6)),
              ("torus", dict(radius=0.7, tube=0.2))]
    bases, tops = {}, {}
    p2, d = panel("base sits on ground (side view, z up)")
    d.line((15, 235, 365, 235), fill=(255, 230, 120), width=3)
    d.text((15, 242), "ground z=0", fill=(255, 230, 120), font=font(13))
    for i, (name, kw) in enumerate(shapes):
        sc, _ = getattr(EasyScene(ground=None), name)(**kw).build()
        lo, hi = mesh_bounds(sc.objects[0])
        bases[name], tops[name] = round(lo[2], 6), round(hi[2], 6)
        if name == "torus":
            # analytic base = position z - tube = 0; tessellation does not
            # sample the exact bottom vertex, mesh min sits 0.0098 above.
            assert abs(pos(sc.objects[0])[2] - kw["tube"]) < 1e-9
            assert 0.0 < lo[2] < 0.01, (name, lo)
        else:
            assert abs(lo[2]) < 1e-5, (name, lo)
        cx = 48 + i * 88
        w = max(26, (hi[0] - lo[0]) * 58)
        h = (hi[2] - lo[2]) * 58
        col = [(255, 150, 80), (120, 200, 255), (140, 255, 170),
               (255, 120, 180)][i]
        if name == "sphere":
            d.ellipse((cx - w / 2, 235 - h, cx + w / 2, 235), fill=col)
        elif name == "torus":
            d.ellipse((cx - w / 2, 235 - h, cx + w / 2, 235), outline=col,
                      width=10)
        else:
            d.rectangle((cx - w / 2, 235 - h, cx + w / 2, 235), fill=col)
        d.text((cx - 30, 262), name, fill=(255, 255, 255), font=font(13))
    d.text((10, 40), "base z=0 exact x3; torus analytic 0 (mesh +0.0098)",
           fill=(180, 255, 180), font=font(13))

    # 3 stack on top: bases 0/1/3, each base == previous top exactly
    shot = EasyScene().stack([
        {"shape": "box", "size": [2, 2, 1]},
        {"shape": "cylinder", "radius": 0.5, "height": 2},
        {"shape": "sphere", "radius": 0.5}])
    scene, _ = shot.build()
    objs = scene.objects[1:]  # skip ground
    zs = [round(pos(o)[2], 6) for o in objs]
    bounds = [mesh_bounds(o) for o in objs]
    assert zs == [0.0, 1.0, 3.0], zs
    for (lo, _), (_, prev_hi) in zip(bounds[1:], bounds):
        assert abs(lo[2] - prev_hi[2]) < 1e-5, bounds
    p3, d = panel("stack on top (box+cylinder+sphere)")
    d.line((60, 255, 320, 255), fill=(255, 230, 120), width=3)
    for (lo, hi), col, lab in zip(bounds, [(255, 150, 80), (120, 200, 255),
                                           (140, 255, 170)],
                                  ["box z0-1", "cyl z1-3", "ball z3-4"]):
        w = (hi[0] - lo[0]) * 54
        y0, y1 = 255 - hi[2] * 45, 255 - lo[2] * 45
        if "ball" in lab:
            d.ellipse((190 - w / 2, y0, 190 + w / 2, y1), fill=col)
        else:
            d.rectangle((190 - w / 2, y0, 190 + w / 2, y1), fill=col)
        d.text((275, (y0 + y1) / 2 - 8), lab, fill=(255, 255, 255),
               font=font(14))
    d.text((10, 40), "bases 0,1,3 = previous tops, no gap/overlap",
           fill=(180, 255, 180), font=font(14))

    # 4 row/grid/circle: counts, centred row, grid lattice, circle radius
    row_sc, _ = EasyScene(ground=None).row(
        {"shape": "cube", "size": 0.5}, count=4, spacing=2).build()
    row_xs = sorted(pos(o)[0] for o in row_sc.objects)
    assert row_xs == [-3.0, -1.0, 1.0, 3.0], row_xs
    grid_sc, _ = EasyScene(ground=None).grid(
        {"shape": "cube", "size": 0.5}, rows=2, cols=3, spacing=1).build()
    grid_xy = sorted((pos(o)[0], pos(o)[1]) for o in grid_sc.objects)
    assert grid_xy == [(-1.0, -0.5), (-1.0, 0.5), (0.0, -0.5),
                       (0.0, 0.5), (1.0, -0.5), (1.0, 0.5)], grid_xy
    circ_sc, _ = EasyScene(ground=None).circle(
        {"shape": "cone", "height": 1}, count=8, radius=4).build()
    radii = [math.hypot(pos(o)[0], pos(o)[1]) for o in circ_sc.objects]
    assert len(radii) == 8 and all(abs(r - 4.0) < 1e-9 for r in radii), radii
    p4, d = panel("row grid circle layouts (top view)")
    for x in row_xs:
        d.rectangle((55 + x * 13, 62, 67 + x * 13, 74), fill=(255, 150, 80))
    d.text((105, 58), "row x4 centred", fill=(255, 255, 255), font=font(14))
    for x, y in grid_xy:
        d.rectangle((48 + x * 22, 112 - y * 22, 62 + x * 22, 126 - y * 22),
                    fill=(120, 200, 255))
    d.text((105, 108), "grid 2x3 = 6", fill=(255, 255, 255), font=font(14))
    d.ellipse((28, 158, 92, 222), outline=(90, 100, 120), width=2)
    for o in circ_sc.objects:
        x, y, _ = pos(o)
        d.ellipse((57 + x * 7, 187 - y * 7, 63 + x * 7, 193 - y * 7),
                  fill=(140, 255, 170))
    d.text((105, 180), "circle x8, r=4.0 exact", fill=(255, 255, 255),
           font=font(14))
    d.text((10, 248), "counts 4/6/8; row centred on x=0",
           fill=(180, 255, 180), font=font(14))

    m["placement"] = {"positions": [list(p) for p in got],
                      "bad_at_raises": True, "base_z": bases, "top_z": tops,
                      "stack_bases": zs,
                      "stack_tops": [round(hi[2], 6) for _, hi in bounds],
                      "row_xs": row_xs, "grid_xy": [list(p) for p in grid_xy],
                      "circle_count": len(radii),
                      "circle_radius": round(radii[0], 9)}
    return sheet([(p1, "1 position at xyz"), (p2, "2 base sits on ground"),
                  (p3, "3 stack on top"), (p4, "4 row grid circle layouts")],
                 "WAVE18 BREADTH1  Object placement (isolated)",
                 PROOF / "wave18_breadth1_placement.png")


# ----------------------------------------------------------------- colors
def swatch(d, box, rgb, label):
    d.rectangle(box, fill=rgb, outline=(200, 200, 200), width=2)
    d.text((box[0] + 2, box[3] + 6), label, fill=(255, 255, 255), font=font(13))


def color_sheet(m):
    # 1 srgb<->linear roundtrip: known value, curve below diagonal, err ~0
    vals = [i / 20 for i in range(21)]
    max_err = max(abs(linear_to_srgb(srgb_to_linear(v)) - v) for v in vals)
    assert abs(srgb_to_linear(0.5) - 0.2140) < 5e-4
    assert srgb_to_linear(0.0) == 0.0 and srgb_to_linear(1.0) == 1.0
    assert max_err < 1e-6, max_err
    assert len(srgb_to_linear((0.5, 0.5, 0.5))) == 3
    p1, d = panel("srgb linear roundtrip")
    box = (55, 50, 335, 235)
    d.rectangle(box, outline=(90, 100, 120), width=2)
    d.line((box[0], box[3], box[2], box[1]), fill=(90, 100, 120), width=2)
    pts = [(box[0] + v * (box[2] - box[0]),
            box[3] - srgb_to_linear(v) * (box[3] - box[1])) for v in vals]
    d.line(pts, fill=(255, 200, 80), width=4)
    mx, my = box[0] + 0.5 * 280, box[3] - srgb_to_linear(0.5) * 185
    d.ellipse((mx - 7, my - 7, mx + 7, my + 7), fill=(255, 120, 120))
    d.text((mx + 12, my - 8), "0.5 -> 0.2140", fill=(255, 255, 255),
           font=font(14))
    d.text((10, 248), f"roundtrip max err={max_err:.1e}; ends 0/1 exact",
           fill=(180, 255, 180), font=font(14))

    # 2 role color spaces: colour roles srgb, data roles non-color, bad raises
    roles = ["albedo", "emissive", "roughness", "metallic", "normal", "ao",
             "height"]
    spaces = {r: color_space_for_role(r) for r in roles}
    assert spaces["albedo"] == spaces["emissive"] == "srgb"
    assert all(spaces[r] == "non-color" for r in roles[2:]), spaces
    try:
        color_space_for_role("sparkle")
        raise AssertionError("bad role accepted")
    except TextureError:
        pass
    p2, d = panel("role color spaces")
    for i, r in enumerate(roles):
        x, y = 18 + (i % 2) * 185, 52 + (i // 2) * 48
        col = (60, 160, 90) if spaces[r] == "srgb" else (60, 90, 170)
        d.rectangle((x, y, x + 168, y + 38), fill=col)
        d.text((x + 8, y + 9), f"{r}: {spaces[r]}", fill=(255, 255, 255),
               font=font(15))
    d.text((10, 252), "unknown role 'sparkle' raises TextureError",
           fill=(180, 255, 180), font=font(14))

    # 3 convert color space: 128 -> 55 -> 128, labels, alpha untouched
    tex = solid("#808080", size=4)
    lin = tex.convert_color_space("linear")
    back = lin.convert_color_space("srgb")
    assert tex.color_space == "srgb" and lin.color_space == "linear"
    assert abs(lin.pixel(0, 0)[0]
               - round(srgb_to_linear(128 / 255) * 255)) <= 1
    assert abs(back.pixel(0, 0)[0] - 128) <= 1
    alpha = solid((128, 128, 128, 77), size=2, channels=4)
    assert alpha.convert_color_space("linear").pixel(0, 0)[3] == 77
    p3, d = panel("convert color space (#808080)")
    for i, (t, lab) in enumerate([(tex, "srgb 128"), (lin, "linear 55"),
                                  (back, "back 128")]):
        x = 22 + i * 122
        swatch(d, (x, 70, x + 100, 180), t.pixel(0, 0), lab)
        if i < 2:
            d.text((x + 103, 112), ">", fill=(255, 230, 120), font=font(20, True))
    d.text((10, 225), "same colour, encoded darker in linear;",
           fill=(180, 220, 255), font=font(14))
    d.text((10, 250), "roundtrip +-1; alpha 77 preserved",
           fill=(180, 255, 180), font=font(14))

    # 4 average / material color: checker avg 0.5 grey, solid exact hex
    chk = checker(size=64, squares=2, color1="#000000", color2="#ffffff")
    avg = chk.average_color()
    assert all(abs(a - 0.5) < 0.01 for a in avg), avg
    assert chk.material_color() == "#808080"
    orange = solid("#ff8000", size=8)
    assert orange.material_color() == "#ff8000"
    assert abs(orange.average_color()[1] - 128 / 255) < 1e-9
    p4, d = panel("average material color")
    img = Image.frombytes("RGB", (chk.width, chk.height), chk.data)
    p4.paste(img.resize((110, 110), Image.NEAREST), (20, 55))
    d.text((20, 172), "checker B/W", fill=(255, 255, 255), font=font(13))
    d.text((140, 100), ">", fill=(255, 230, 120), font=font(22, True))
    swatch(d, (175, 55, 285, 165), (128, 128, 128), "avg #808080")
    swatch(d, (20, 215, 110, 265), (255, 128, 0), "solid #ff8000")
    d.text((150, 228), "material_color exact",
           fill=(180, 255, 180), font=font(14))

    m["color_spaces"] = {
        "srgb_half_to_linear": round(srgb_to_linear(0.5), 6),
        "roundtrip_max_err": max_err, "role_spaces": spaces,
        "bad_role_raises": True,
        "convert_128_linear_pixel": lin.pixel(0, 0)[0],
        "convert_back_pixel": back.pixel(0, 0)[0], "alpha_preserved": 77,
        "checker_average": [round(a, 6) for a in avg],
        "checker_material_color": chk.material_color(),
        "solid_material_color": orange.material_color()}
    return sheet([(p1, "5 srgb linear roundtrip"), (p2, "6 role color spaces"),
                  (p3, "7 convert color space"),
                  (p4, "8 average material color")],
                 "WAVE18 BREADTH1  Color spaces (isolated)",
                 PROOF / "wave18_breadth1_colorspaces.png")


# --------------------------------------------------------------- profiles
def draw_mesh(d, mesh, box, base=(120, 200, 255), top_view=False):
    """Filled faces of the real mesh, painter-sorted, flat-shaded."""
    verts = mesh.vertices
    if top_view:
        proj = [(v[0], v[1]) for v in verts]
        depth = [v[2] for v in verts]
    else:  # profile is XZ, extrusion depth along Y: oblique projection
        proj = [(v[0] - 0.42 * v[1], v[2] - 0.22 * v[1]) for v in verts]
        depth = [-v[1] for v in verts]
    xs = [p[0] for p in proj]; ys = [p[1] for p in proj]
    s = min((box[2] - box[0]) / max(max(xs) - min(xs), 1e-9),
            (box[3] - box[1]) / max(max(ys) - min(ys), 1e-9))

    def tr(p):
        return (box[0] + (p[0] - min(xs)) * s, box[3] - (p[1] - min(ys)) * s)
    normals = mesh.flat_normals()
    order = sorted(range(len(mesh.faces)),
                   key=lambda i: sum(depth[j] for j in mesh.faces[i]))
    for i in order:
        n = normals[i]
        shade = 0.45 + 0.55 * abs(n[1] if not top_view else n[2])
        col = tuple(min(255, int(c * shade)) for c in base)
        d.polygon([tr(proj[j]) for j in mesh.faces[i]], fill=col,
                  outline=(20, 24, 32))


def profile_sheet(m):
    # 1 rectangle extrusion: 8 verts / 12 faces, volume + bounds exact
    rect = extrude_profile(rectangle_profile(2, 3), depth=0.5)
    assert rect.vertex_count == 8 and rect.face_count == 12
    assert abs(rect.signed_volume() - 3.0) < 1e-9
    assert rect.bounds() == ((-1.0, -0.25, 0.0), (1.0, 0.25, 3.0))
    p1, d = panel("rectangle extrusion volume (2x3x0.5)")
    draw_mesh(d, rect, (95, 50, 285, 240))
    d.text((10, 252), "8 verts, 12 faces, volume=3.0 exact",
           fill=(180, 255, 180), font=font(14))

    # 2 concave L: area 5 x depth 2 = 10, notch kept, cap normals +-Y
    ell = extrude_profile([(0, 0), (3, 0), (3, 1), (1, 1), (1, 3), (0, 3)],
                          depth=2)
    assert abs(ell.signed_volume() - 10.0) < 1e-9
    normals = ell.flat_normals()
    assert (0.0, -1.0, 0.0) in normals and (0.0, 1.0, 0.0) in normals
    p2, d = panel("concave L profile (area 5, depth 2)")
    draw_mesh(d, ell, (70, 50, 310, 240), base=(140, 255, 170))
    d.text((10, 252), "volume=10.0; notch kept; caps face -Y/+Y",
           fill=(180, 255, 180), font=font(14))

    # 3 circle disc: 64-gon volume ~ pi*r^2*depth, bounds = diameter
    disc = extrude_profile(circle_profile(1, sides=64), depth=0.1)
    exact = math.pi * 0.1
    assert abs(disc.signed_volume() - exact) < 0.01
    lo, hi = disc.bounds()
    assert lo == (-1.0, -0.05, -1.0) and hi == (1.0, 0.05, 1.0), (lo, hi)
    p3, d = panel("circle profile disc (r=1, 64 sides)")
    draw_mesh(d, disc, (80, 50, 300, 240), base=(255, 170, 90))
    d.text((10, 252),
           f"volume={disc.signed_volume():.4f} vs pi*0.1={exact:.4f}",
           fill=(180, 255, 180), font=font(14))

    # 4 sweep along route: bent smooth route slab + vertical pole volume
    bent = sweep_profile(rectangle_profile(1, 1),
                         route([(0, 0), (5, 0), (5, 5)], smooth=True))
    assert bent.signed_volume() > 0
    blo, bhi = bent.bounds()
    assert bhi[0] > 5.0 and bhi[1] > 5.0 and abs(bhi[2] - 1.0) < 1e-9
    pole = sweep_profile(circle_profile(0.2, sides=16),
                         route([(0, 0, 0), (0, 0, 6)]))
    assert abs(pole.signed_volume() - math.pi * 0.04 * 6) < 0.02
    p4, d = panel("sweep along route (bent, top view)")
    draw_mesh(d, bent, (70, 48, 300, 238), base=(255, 130, 180),
              top_view=True)
    d.text((10, 250),
           f"bent vol={bent.signed_volume():.2f}; vertical pole "
           f"vol={pole.signed_volume():.3f}", fill=(180, 255, 180),
           font=font(14))

    m["profiles"] = {
        "rect_verts": rect.vertex_count, "rect_faces": rect.face_count,
        "rect_volume": rect.signed_volume(),
        "rect_bounds": [list(b) for b in rect.bounds()],
        "l_volume": ell.signed_volume(), "l_cap_normals_pm_y": True,
        "disc_volume": round(disc.signed_volume(), 6),
        "disc_exact_pi_depth": round(exact, 6),
        "disc_bounds": [list(lo), list(hi)],
        "bent_sweep_volume": round(bent.signed_volume(), 6),
        "bent_sweep_bounds": [list(blo), list(bhi)],
        "pole_sweep_volume": round(pole.signed_volume(), 6)}
    return sheet([(p1, "9 rectangle extrusion volume"),
                  (p2, "10 concave L profile"),
                  (p3, "11 circle profile disc"),
                  (p4, "12 sweep along route")],
                 "WAVE18 BREADTH1  Profile extrusion (isolated)",
                 PROOF / "wave18_breadth1_profiles.png")


ROWS = [
    ("Object placement", "position at xyz", "EasyScene.add/at",
     "test_bad_position"),
    ("Object placement", "base sits on ground", "EasyScene.__init__",
     "test_torus_base_sits_at_at"),
    ("Object placement", "stack on top", "EasyScene.stack",
     "test_stack_places_on_top"),
    ("Object placement", "row grid circle layouts", "EasyScene.row/grid/circle",
     "test_row_grid_circle_counts"),
    ("Color spaces", "srgb linear roundtrip", "srgb_to_linear/linear_to_srgb",
     "test_srgb_linear_roundtrip_and_known_value"),
    ("Color spaces", "role color spaces", "color_space_for_role",
     "test_role_color_spaces"),
    ("Color spaces", "convert color space", "Texture.convert_color_space",
     "test_convert_channels_and_space"),
    ("Color spaces", "average material color",
     "Texture.average_color/material_color", "test_average_and_material_color"),
    ("Profile extrusion", "rectangle extrusion volume",
     "extrude_profile/rectangle_profile",
     "test_rectangle_extrusion_volume_bounds_counts"),
    ("Profile extrusion", "concave L profile", "extrude_profile",
     "test_concave_l_profile"),
    ("Profile extrusion", "circle profile disc",
     "circle_profile/extrude_profile", "test_circle_profile_extrudes_to_disc"),
    ("Profile extrusion", "sweep along route", "sweep_profile/route",
     "test_sweep_along_route_and_vertical_path"),
]


def main():
    t0 = time.time()
    PROOF.mkdir(exist_ok=True)
    m = {}
    files = {"placement": placement_sheet(m), "colorspaces": color_sheet(m),
             "profiles": profile_sheet(m)}
    imgs = [Image.open(files[k]) for k in ("placement", "colorspaces",
                                           "profiles")]
    w = 900
    scaled = [im.resize((w, int(im.height * w / im.width))) for im in imgs]
    contact = Image.new("RGB", (w, sum(i.height for i in scaled)), BG)
    y = 0
    for im in scaled:
        contact.paste(im, (0, y)); y += im.height
    contact_path = PROOF / "wave18_breadth1_contact.png"
    contact.save(contact_path)
    files["contact"] = str(contact_path)
    out = {
        "wave": "wave18_breadth1",
        "rows_candidate_flip": [
            {"parent": p, "row": r, "api": a, "named_test": t,
             "prior_status": "API+TEST, NO INSPECTED PROOF",
             "not_flipped_wave13_14_16_17": True}
            for p, r, a, t in ROWS],
        "row_count": len(ROWS),
        "metrics": m, "files": files,
        "checks_all_true": True,
        "seconds": round(time.time() - t0, 2),
        "note": "Candidates only; CHECKLIST-FINAL not edited. Recount decides.",
    }
    (PROOF / "wave18_breadth1.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
