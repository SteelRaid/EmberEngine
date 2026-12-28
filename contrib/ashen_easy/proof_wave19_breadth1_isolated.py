"""Wave19 breadth1 isolated proofs: 12 API+TEST-no-proof rows, 3 parents.

Rows (none flipped in wave14/16/17/18 breadth recounts):
  Texture sampling: wrap modes | bilinear midpoint | checker pattern |
    gradient directions stops
  Curve geometry: sample evenly spacing | point at distance clamps |
    bounds contain samples | dashes dash gap
  Scatter placement: scatter rect determinism | scatter disc ring shape |
    min distance respected | avoid clearing rect
Each row gets its own labelled panel; every claim asserted numerically
from the real API before the sheet is written. No CHECKLIST edit.
Local only. Freeze: heavy work must finish before 08:00 IST (in JSON).
Run: python proof_wave19_breadth1_isolated.py
"""
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from ashen_easy.curves import (  # noqa: E402
    CurveError, bezier, cubic_bezier, quadratic_bezier, route)
from ashen_easy.physics import scatter  # noqa: E402
from ashen_easy.textures import (  # noqa: E402
    Sampler, Texture, TextureError, checker, gradient)

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (16, 18, 24)
PW, PH = 380, 300
IST = timezone(timedelta(hours=5, minutes=30))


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


def rgb01(c):
    return tuple(round(v * 255) for v in c)


# --------------------------------------------------------- texture sampling
def tex2x2():
    return Texture.from_pixels(
        [[(255, 0, 0), (0, 255, 0)], [(0, 0, 255), (255, 255, 255)]],
        sampler=Sampler.make(filter="nearest"))


def texture_sheet(m):
    tex = tex2x2()
    # 1 wrap modes: same 2x2, only wrap changes; repeat/clamp/mirrored differ
    rep = [tex.sample(1.25, 0.75), tex.sample(-0.75, 0.75)]
    cl = tex.with_params(wrap="clamp")
    mi = tex.with_params(wrap="mirrored")
    assert rep == [(1.0, 0.0, 0.0)] * 2
    assert cl.sample(5.0, 0.75) == (0.0, 1.0, 0.0)
    assert cl.sample(-5.0, 0.75) == (1.0, 0.0, 0.0)
    assert mi.sample(1.25, 0.75) == (0.0, 1.0, 0.0)
    assert mi.sample(2.25, 0.75) == (1.0, 0.0, 0.0)
    p1, d = panel("wrap modes (2x2, u outside 0..1)")
    rows = [("repeat  u=1.25 / -0.75", rep[0], rep[1]),
            ("clamp   u=5 / -5", cl.sample(5.0, 0.75), cl.sample(-5.0, 0.75)),
            ("mirror  u=1.25 / 2.25", mi.sample(1.25, 0.75),
             mi.sample(2.25, 0.75))]
    for i, (lab, a, b) in enumerate(rows):
        y = 60 + i * 62
        d.text((14, y), lab, fill=(255, 255, 255), font=font(14))
        d.rectangle((14, y + 22, 74, y + 52), fill=rgb01(a),
                    outline=(200, 200, 200))
        d.rectangle((86, y + 22, 146, y + 52), fill=rgb01(b),
                    outline=(200, 200, 200))
    d.text((170, 90), "repeat wraps to red;\nclamp sticks to edge;\nmirror flips",
           fill=(180, 220, 255), font=font(14))
    d.text((10, 262), "all 6 samples exact", fill=(180, 255, 180), font=font(14))

    # 2 bilinear midpoint: centre of 4 corners = 0.5 grey, corners stay pure
    lin = tex.with_params(filter="linear")
    mid = lin.sample(0.5, 0.5)
    assert all(abs(c - 0.5) < 1e-6 for c in mid), mid
    near = tex.sample(0.5, 0.5)
    p2, d = panel("bilinear midpoint (filter=linear)")
    for i, c in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255),
                           (255, 255, 255)]):
        x, y = 60 + (i % 2) * 110, 55 + (i // 2) * 110
        d.rectangle((x, y, x + 100, y + 100), fill=c)
    d.ellipse((150, 145, 190, 185), fill=rgb01(mid), outline=(255, 230, 120),
              width=3)
    d.text((230, 80), "centre sample\n= (0.5,0.5,0.5)\nexact grey", fill=(255, 255, 255),
           font=font(14))
    d.text((10, 262), f"nearest centre={near} (one corner, no blend)",
           fill=(180, 255, 180), font=font(13))

    # 3 checker pattern: corners alternate, rect size honoured
    chk = checker(size=64, squares=2, color1="#000000", color2="#ffffff")
    corners = [chk.pixel(0, 0), chk.pixel(63, 0), chk.pixel(0, 63),
               chk.pixel(63, 63)]
    assert corners == [(0, 0, 0), (255, 255, 255), (255, 255, 255), (0, 0, 0)]
    rect = checker(size=(64, 32), squares=(4, 2))
    assert rect.size == (64, 32)
    p3, d = panel("checker pattern (64px, 2x2 squares)")
    img = Image.frombytes("RGB", (chk.width, chk.height), chk.data)
    p3.paste(img.resize((180, 180), Image.NEAREST), (25, 50))
    d.text((220, 80), "corners B W\n          W B\nalternate exact", fill=(255, 255, 255),
           font=font(14))
    d.text((10, 252), "rect checker size=(64,32) exact",
           fill=(180, 255, 180), font=font(14))

    # 4 gradient directions + stops + radial; bad direction raises
    g = gradient(size=101, color1="#000000", color2="#ffffff")
    assert g.pixel(0, 0)[0] < 5 and g.pixel(100, 0)[0] > 250
    assert abs(g.pixel(50, 0)[0] - 128) <= 2
    up = gradient(size=101, color1="#000000", color2="#ffffff",
                  direction="bottom_to_top")
    assert up.pixel(0, 0)[0] > 250 and up.pixel(0, 100)[0] < 5
    stops = gradient(size=101, stops=[(0, "#000000"), (0.5, "#ff0000"),
                                      (1, "#ffffff")])
    assert stops.pixel(50, 0) == (255, 0, 0)
    radial = gradient(size=101, color1="#000000", color2="#ffffff",
                      direction="radial")
    assert radial.pixel(50, 50)[0] < 5 and radial.pixel(0, 0)[0] > 250
    try:
        gradient(direction="diagonal-ish")
        raise AssertionError("bad direction accepted")
    except TextureError:
        pass
    p4, d = panel("gradient directions stops (101px)")
    for i, t in enumerate((g, up, stops, radial)):
        im = Image.frombytes("RGB", (t.width, t.height), t.data)
        p4.paste(im.resize((78, 78)), (14 + i * 90, 60))
    for i, lab in enumerate(("L->R", "bottom->top", "stops R@.5", "radial")):
        d.text((14 + i * 90, 146), lab, fill=(255, 255, 255), font=font(12))
    d.text((10, 200), "ends <5 / >250; mid 128+-2; stop exact red;",
           fill=(180, 220, 255), font=font(13))
    d.text((10, 226), "radial centre dark, corner bright; bad dir raises",
           fill=(180, 255, 180), font=font(13))

    m["texture_sampling"] = {
        "repeat": [list(c) for c in rep],
        "clamp": [list(cl.sample(5.0, 0.75)), list(cl.sample(-5.0, 0.75))],
        "mirrored": [list(mi.sample(1.25, 0.75)), list(mi.sample(2.25, 0.75))],
        "bilinear_mid": list(mid), "nearest_mid": list(near),
        "checker_corners": [list(c) for c in corners],
        "rect_checker_size": list(rect.size),
        "gradient_ends_mid": [g.pixel(0, 0)[0], g.pixel(50, 0)[0],
                              g.pixel(100, 0)[0]],
        "stops_mid": list(stops.pixel(50, 0)),
        "radial_centre_corner": [radial.pixel(50, 50)[0],
                                 radial.pixel(0, 0)[0]]}
    return sheet([(p1, "1 wrap modes"), (p2, "2 bilinear midpoint"),
                  (p3, "3 checker pattern"), (p4, "4 gradient directions stops")],
                 "WAVE19 BREADTH1  Texture sampling (isolated)",
                 PROOF / "wave19_breadth1_textures.png")


# ----------------------------------------------------------- curve geometry
def curve_sheet(m):
    # 1 sample_evenly: chord gaps near-equal vs raw t steps bunching
    c = cubic_bezier((0, 0, 0), (0, 10, 0), (10, 10, 0), (10, 0, 0))
    pts = c.sample_evenly(11)
    gaps = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    ratio = max(gaps) / min(gaps)
    assert ratio < 1.15, ratio
    assert abs(sum(gaps) - c.length()) < 0.05 * c.length()
    raw = [c.point(i / 10) for i in range(11)]
    raw_gaps = [math.dist(a, b) for a, b in zip(raw, raw[1:])]
    raw_ratio = max(raw_gaps) / min(raw_gaps)
    p1, d = panel("sample evenly spacing (cubic arch)")
    for series, col, dy, lab in ((pts, (120, 200, 255), 0, "evenly"),
                                 (raw, (255, 150, 80), 95, "raw t steps")):
        xy = [(45 + p[0] * 29, 140 + dy - p[1] * 8.5) for p in series]
        d.line(xy, fill=col, width=2)
        for x, y in xy:
            d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=col)
        d.text((45, 150 + dy), lab, fill=col, font=font(13))
    d.text((10, 262), f"gap ratio even={ratio:.3f} <1.15; raw t={raw_ratio:.2f}",
           fill=(180, 255, 180), font=font(13))

    # 2 point_at_distance clamps both ends, exact along straight line
    line = bezier([(0, 0, 0), (10, 0, 0)])
    assert line.point_at_distance(-5) == (0.0, 0.0, 0.0)
    assert line.point_at_distance(99) == (10.0, 0.0, 0.0)
    assert abs(line.point_at_distance(2.5)[0] - 2.5) < 1e-6
    p2, d = panel("point at distance clamps (0..10 line)")
    d.line((45, 150, 335, 150), fill=(120, 200, 255), width=5)
    for dist, lab, col in ((-5, "-5 -> 0", (255, 120, 120)),
                           (2.5, "2.5 -> 2.5", (140, 255, 170)),
                           (99, "99 -> 10", (255, 120, 120))):
        x = 45 + line.point_at_distance(dist)[0] * 29
        d.ellipse((x - 9, 141, x + 9, 159), fill=col)
        d.text((min(x - 28, 265), 105 if dist == 2.5 else 175), lab,
               fill=(255, 255, 255), font=font(14))
    d.text((10, 240), "out-of-range clamps to ends, never extrapolates",
           fill=(180, 255, 180), font=font(14))

    # 3 bounds contain samples: apex y=5/z=2 inside, x exact 0..10
    q = quadratic_bezier((0, 0, 0), (5, 10, 4), (10, 0, 0))
    lo, hi = q.bounds()
    assert lo[0] == 0.0 and hi[0] == 10.0
    assert abs(hi[1] - 5.0) < 0.05 and abs(hi[2] - 2.0) < 0.05
    samples = [q.point(i / 100) for i in range(101)]
    # bounds() is sampled: apex sits 0.00013 above hi -- stated, not hidden
    excursion = max(max(lo[k] - s[k], s[k] - hi[k], 0.0)
                    for s in samples for k in range(3))
    assert excursion < 0.001, excursion
    p3, d = panel("bounds contain samples (quad arch)")
    bx = lambda x: 45 + x * 29  # noqa: E731
    by = lambda y: 235 - y * 34  # noqa: E731
    d.rectangle((bx(lo[0]), by(hi[1]), bx(hi[0]), by(lo[1])),
                outline=(255, 230, 120), width=3)
    d.line([(bx(s[0]), by(s[1])) for s in samples], fill=(120, 200, 255),
           width=4)
    d.text((bx(5) - 55, by(5) - 28), "apex y=5.0", fill=(255, 255, 255),
           font=font(14))
    d.text((10, 258), f"bounds x0..10 y..{hi[1]:.2f} z..{hi[2]:.2f}; "
           "101 samples, excursion <0.001", fill=(180, 255, 180), font=font(13))

    # 4 dashes: dash2/gap1 over 10 = 4 dashes, corner vertex kept, dash0 raises
    r = route([(0, 0), (10, 0)])
    dashes = r.dashes(dash=2, gap=1)
    spans = [(seg[0][0], seg[-1][0]) for seg in dashes]
    assert spans == [(0.0, 2.0), (3.0, 5.0), (6.0, 8.0), (9.0, 10.0)], spans
    bent_first = route([(0, 0), (1, 0), (1, 9)]).dashes(dash=3, gap=1)[0]
    assert (1.0, 0.0, 0.0) in bent_first
    try:
        r.dashes(dash=0)
        raise AssertionError("dash=0 accepted")
    except CurveError:
        pass
    p4, d = panel("dashes dash gap (2/1, len 10)")
    d.line((45, 120, 335, 120), fill=(70, 80, 95), width=3)
    for a, b in spans:
        d.line((45 + a * 29, 120, 45 + b * 29, 120), fill=(140, 255, 170),
               width=10)
        d.text((45 + a * 29, 140), f"{a:g}-{b:g}", fill=(255, 255, 255),
               font=font(13))
    d.text((10, 195), "4 dashes; gaps 2-3, 5-6, 8-9 empty;", fill=(180, 220, 255),
           font=font(14))
    d.text((10, 222), "corner inside dash kept; dash=0 raises",
           fill=(180, 255, 180), font=font(14))

    m["curve_geometry"] = {
        "even_gap_ratio": round(ratio, 4), "raw_t_gap_ratio": round(raw_ratio, 4),
        "curve_length": round(c.length(), 4),
        "clamp_low": list(line.point_at_distance(-5)),
        "clamp_high": list(line.point_at_distance(99)),
        "at_2p5": list(line.point_at_distance(2.5)),
        "bounds": [list(lo), list(hi)], "samples_checked": 101,
        "max_excursion_sampled_bounds": round(excursion, 6),
        "dash_spans": [list(s) for s in spans],
        "bent_corner_kept": True}
    return sheet([(p1, "5 sample evenly spacing"),
                  (p2, "6 point at distance clamps"),
                  (p3, "7 bounds contain samples"), (p4, "8 dashes dash gap")],
                 "WAVE19 BREADTH1  Curve geometry (isolated)",
                 PROOF / "wave19_breadth1_curves.png")


# -------------------------------------------------------- scatter placement
def scatter_sheet(m):
    # 1 rect determinism: same seed identical, bounds/scale/rot ranges, seed6 differs
    a = scatter(50, center=(10, 0, 1), size=(20, 10), seed=5)
    b = scatter(50, center=(10, 0, 1), size=(20, 10), seed=5)
    assert a == b and len(a) == 50
    assert all(0 <= p.position[0] <= 20 and -5 <= p.position[1] <= 5
               and p.position[2] == 1 for p in a)
    assert all(0.8 <= p.scale <= 1.2 and 0 <= p.rotation[2] <= 360 for p in a)
    assert a != scatter(50, center=(10, 0, 1), size=(20, 10), seed=6)
    p1, d = panel("scatter rect determinism (50, seed 5)")
    d.rectangle((45, 55, 335, 225), outline=(255, 230, 120), width=2)
    for p in a:
        x, y = 45 + p.position[0] * 14.5, 140 - p.position[1] * 17
        d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(120, 200, 255))
    d.text((10, 245), "seed5 twice identical; seed6 differs; z=1 all",
           fill=(180, 255, 180), font=font(13))

    # 2 disc vs ring: disc inside r5, ring exactly on r5
    disc = scatter(100, radius=5, seed=1)
    disc_r = [math.hypot(p.position[0], p.position[1]) for p in disc]
    assert max(disc_r) <= 5.001
    ring = scatter(20, radius=5, shape="ring", seed=1)
    ring_r = [math.hypot(p.position[0], p.position[1]) for p in ring]
    assert all(abs(r - 5) < 1e-9 for r in ring_r)
    p2, d = panel("scatter disc ring shape (r=5)")
    for cx, pts, col, lab in ((100, disc, (120, 200, 255), "disc x100"),
                              (285, ring, (255, 170, 90), "ring x20")):
        d.ellipse((cx - 68, 62, cx + 68, 198), outline=(90, 100, 120), width=2)
        for p in pts:
            x, y = cx + p.position[0] * 13.6, 130 - p.position[1] * 13.6
            d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=col)
        d.text((cx - 38, 212), lab, fill=(255, 255, 255), font=font(14))
    d.text((10, 258), f"disc max r={max(disc_r):.3f}<=5; ring r=5 exact",
           fill=(180, 255, 180), font=font(13))

    # 3 min distance: every pair >= 2.0
    pts = scatter(40, size=(30, 30), seed=2, min_distance=2.0)
    pair_min = min(math.hypot(p.position[0] - q.position[0],
                              p.position[1] - q.position[1])
                   for i, p in enumerate(pts) for q in pts[i + 1:])
    assert pair_min >= 2.0 - 1e-9, pair_min
    p3, d = panel("min distance respected (40, min 2.0)")
    d.rectangle((60, 45, 320, 245), outline=(90, 100, 120), width=2)
    for p in pts:
        x, y = 190 + p.position[0] * 8.6, 145 - p.position[1] * 6.6
        d.ellipse((x - 8.6, y - 6.6, x + 8.6, y + 6.6), outline=(60, 90, 120))
        d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(140, 255, 170))
    d.text((10, 262), f"closest pair {pair_min:.3f} >= 2.0 (780 pairs)",
           fill=(180, 255, 180), font=font(13))

    # 4 avoid clearing + rect: none inside r4 circle or 4..8 square
    pts = scatter(80, size=(20, 20), seed=3, avoid=[(0, 0, 4)],
                  avoid_rects=[(6, 6, 4, 4)])
    assert all(math.hypot(p.position[0], p.position[1]) >= 4 for p in pts)
    assert all(not (4 < p.position[0] < 8 and 4 < p.position[1] < 8)
               for p in pts)
    min_r = min(math.hypot(p.position[0], p.position[1]) for p in pts)
    p4, d = panel("avoid clearing rect (80)")
    sc = lambda v: 190 + v * 13  # noqa: E731
    sy = lambda v: 145 - v * 13  # noqa: E731
    d.ellipse((sc(-4), sy(4), sc(4), sy(-4)), outline=(255, 120, 120), width=3)
    d.rectangle((sc(4), sy(8), sc(8), sy(4)), outline=(255, 120, 120), width=3)
    for p in pts:
        x, y = sc(p.position[0]), sy(p.position[1])
        d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(120, 200, 255))
    d.text((10, 262), f"0 inside either zone; closest r={min_r:.2f}>=4",
           fill=(180, 255, 180), font=font(13))

    m["scatter_placement"] = {
        "rect_count": len(a), "seed5_identical": True, "seed6_differs": True,
        "disc_max_r": round(max(disc_r), 4), "ring_r_exact": 5.0,
        "min_pair_distance": round(pair_min, 4), "pairs_checked": 780,
        "avoid_count": len(pts), "avoid_min_r": round(min_r, 4)}
    return sheet([(p1, "9 scatter rect determinism"),
                  (p2, "10 scatter disc ring shape"),
                  (p3, "11 min distance respected"),
                  (p4, "12 avoid clearing rect")],
                 "WAVE19 BREADTH1  Scatter placement (isolated)",
                 PROOF / "wave19_breadth1_scatter.png")


ROWS = [
    ("Texture sampling", "wrap modes", "Texture.sample/with_params",
     "test_wrap_modes"),
    ("Texture sampling", "bilinear midpoint", "Texture.sample filter=linear",
     "test_bilinear_midpoint"),
    ("Texture sampling", "checker pattern", "checker",
     "test_checker_pattern"),
    ("Texture sampling", "gradient directions stops", "gradient",
     "test_gradient_directions_and_stops"),
    ("Curve geometry", "sample evenly spacing", "BezierCurve.sample_evenly",
     "test_sample_evenly_equal_spacing"),
    ("Curve geometry", "point at distance clamps",
     "BezierCurve.point_at_distance",
     "test_point_at_distance_clamps_and_midpoint"),
    ("Curve geometry", "bounds contain samples", "BezierCurve.bounds",
     "test_bounds_contain_samples"),
    ("Curve geometry", "dashes dash gap", "RouteLine.dashes",
     "test_dashes_cover_dash_gap_pattern"),
    ("Scatter placement", "scatter rect determinism", "physics.scatter",
     "test_scatter_rect_bounds_count_determinism"),
    ("Scatter placement", "scatter disc ring shape", "physics.scatter shape",
     "test_scatter_disc_and_ring_shape"),
    ("Scatter placement", "min distance respected",
     "physics.scatter min_distance", "test_min_distance_respected"),
    ("Scatter placement", "avoid clearing rect",
     "physics.scatter avoid/avoid_rects", "test_avoid_clearing_and_rect"),
]


def main():
    t0 = time.time()
    started = datetime.now(IST)
    PROOF.mkdir(exist_ok=True)
    m = {}
    files = {"textures": texture_sheet(m), "curves": curve_sheet(m),
             "scatter": scatter_sheet(m)}
    imgs = [Image.open(files[k]) for k in ("textures", "curves", "scatter")]
    w = 900
    scaled = [im.resize((w, int(im.height * w / im.width))) for im in imgs]
    contact = Image.new("RGB", (w, sum(i.height for i in scaled)), BG)
    y = 0
    for im in scaled:
        contact.paste(im, (0, y)); y += im.height
    contact_path = PROOF / "wave19_breadth1_contact.png"
    contact.save(contact_path)
    files["contact"] = str(contact_path)
    finished = datetime.now(IST)
    out = {
        "wave": "wave19_breadth1",
        "rows_candidate_flip": [
            {"parent": p, "row": r, "api": a, "named_test": t,
             "prior_status": "API+TEST, NO INSPECTED PROOF",
             "not_flipped_wave14_16_17_18": True}
            for p, r, a, t in ROWS],
        "row_count": len(ROWS),
        "metrics": m, "files": files,
        "checks_all_true": True,
        "seconds": round(time.time() - t0, 2),
        "started_ist": started.isoformat(),
        "finished_ist": finished.isoformat(),
        "freeze_heavy_before_0800_ist": finished.hour < 8,
        "note": "Candidates only; CHECKLIST-FINAL not edited. Recount decides.",
    }
    (PROOF / "wave19_breadth1.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
