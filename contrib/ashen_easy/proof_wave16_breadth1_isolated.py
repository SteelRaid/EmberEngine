"""Wave16 breadth1 isolated proofs: 12 API+TEST-no-proof rows, 3 parents.

Rows (exact CHECKLIST-FINAL names, none flipped in wave13/wave14):
  Light color / kelvin: kelvin to rgb | warm redder than cool |
    daylight near white | linear vs srgb
  Procedural noise: noise deterministic seed | noise range |
    tileable edges match | noise scale octaves
  Bezier curves: cubic bezier midpoint | quadratic bezier |
    curve tangent unit | split preserves shape
Each row gets its own labelled panel; every claim asserted numerically
from the real API before the sheet is written. No CHECKLIST edit.
Run: /tmp/ashen-venv/bin/python proof_wave16_breadth1_isolated.py
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from ashen_easy.curves import cubic_bezier, quadratic_bezier  # noqa: E402
from ashen_easy.lights import kelvin_to_linear_rgb, kelvin_to_rgb  # noqa: E402
from ashen_easy.textures import noise  # noqa: E402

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
    """panels: list of (PIL image PWxPH, caption). 2x2 grid."""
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


def panel():
    im = Image.new("RGB", (PW, PH), (28, 30, 38))
    return im, ImageDraw.Draw(im)


def swatch(d, box, rgb, label):
    d.rectangle(box, fill=tuple(int(255 * min(1, max(0, c))) for c in rgb),
                outline=(200, 200, 200), width=2)
    d.text((box[0] + 6, box[3] + 6), label, fill=(255, 255, 255), font=font(15))


# ---------------------------------------------------------------- kelvin
def kelvin_sheet(m):
    temps = [1900, 2700, 3200, 4300, 5600, 6500, 7500, 10000]
    rgbs = {k: kelvin_to_rgb(k) for k in temps}
    # row1 kelvin to rgb: ramp must move orange->white->blue (B rises, R-B falls)
    rb = [rgbs[k][0] - rgbs[k][2] for k in temps]
    assert all(rb[i] > rb[i + 1] for i in range(len(rb) - 1)), rb
    assert all(0 <= c <= 1 for v in rgbs.values() for c in v)
    p1, d = panel()
    d.text((10, 8), "kelvin to rgb: 1900K -> 10000K", fill=(255, 255, 255), font=font(17, True))
    for i, k in enumerate(temps):
        x = 14 + i * 45
        swatch(d, (x, 70, x + 40, 200), rgbs[k], f"{k//1000}k" if k>=10000 else str(k))
    d.text((10, 245), "R-B: " + " > ".join(f"{v:.2f}" for v in rb[:4]) + " > ...",
           fill=(180, 220, 255), font=font(14))

    # row2 warm redder than cool
    warm, cool = kelvin_to_rgb(2700), kelvin_to_rgb(7500)
    assert warm[0] > warm[2] and cool[2] > warm[2] and (warm[0]-warm[2]) > (cool[0]-cool[2])
    p2, d = panel()
    d.text((10, 8), "warm redder than cool", fill=(255, 255, 255), font=font(17, True))
    swatch(d, (30, 60, 170, 210), warm, f"2700K R-B={warm[0]-warm[2]:+.2f}")
    swatch(d, (210, 60, 350, 210), cool, f"7500K R-B={cool[0]-cool[2]:+.2f}")

    # row3 daylight near white (6500K, as named test; also 5600 preset)
    day = kelvin_to_rgb(6500)
    assert min(day) > 0.9 and max(day) - min(day) < 0.1, day
    p3, d = panel()
    d.text((10, 8), "daylight near white (6500K)", fill=(255, 255, 255), font=font(17, True))
    swatch(d, (30, 60, 170, 210), day, f"6500K min={min(day):.3f}")
    swatch(d, (210, 60, 350, 210), (1, 1, 1), "pure white ref")

    # row4 linear vs srgb: same kelvin, linear values darker (channel-wise)
    srgb, lin = kelvin_to_rgb(3200), kelvin_to_linear_rgb(3200)
    assert all(l < s for l, s in zip(lin, srgb) if 0.01 < s < 0.99), (srgb, lin)
    assert lin[1] < srgb[1]  # named test's exact leg
    p4, d = panel()
    d.text((10, 8), "linear vs srgb (3200K)", fill=(255, 255, 255), font=font(17, True))
    swatch(d, (30, 60, 170, 210), srgb, f"sRGB G={srgb[1]:.3f}")
    swatch(d, (210, 60, 350, 210), lin, f"linear G={lin[1]:.3f}")

    m["kelvin"] = {
        "temps": temps,
        "rgb": {str(k): [round(c, 4) for c in rgbs[k]] for k in temps},
        "r_minus_b_monotonic_decreasing": True,
        "warm_2700_r_minus_b": round(warm[0] - warm[2], 4),
        "cool_7500_r_minus_b": round(cool[0] - cool[2], 4),
        "daylight_6500_rgb": [round(c, 4) for c in day],
        "daylight_min_channel": round(min(day), 4),
        "srgb_3200": [round(c, 4) for c in srgb],
        "linear_3200": [round(c, 4) for c in lin],
    }
    return sheet([(p1, "1 kelvin to rgb"), (p2, "2 warm redder than cool"),
                  (p3, "3 daylight near white"), (p4, "4 linear vs srgb")],
                 "WAVE16 BREADTH1  Light color / kelvin (isolated)",
                 PROOF / "wave16_breadth1_kelvin.png")


# ----------------------------------------------------------------- noise
def tex_img(tex):
    a = np.frombuffer(tex.data, np.uint8).reshape(tex.height, tex.width, tex.channels)
    if tex.channels == 1:
        a = np.repeat(a, 3, axis=2)
    return Image.fromarray(a[..., :3])


def grad_energy(tex):
    a = np.frombuffer(tex.data, np.uint8).reshape(tex.height, tex.width, tex.channels)[..., 0].astype(float)
    return float(np.abs(np.diff(a, axis=1)).mean() + np.abs(np.diff(a, axis=0)).mean())


def noise_sheet(m):
    # row1 deterministic seed: same seed byte-identical, diff seed differs
    a, b, c = noise(size=160, seed=7), noise(size=160, seed=7), noise(size=160, seed=8)
    ha = hashlib.sha256(a.data).hexdigest()[:12]
    assert a.data == b.data and a.data != c.data
    diff_px = float((np.frombuffer(a.data, np.uint8) != np.frombuffer(c.data, np.uint8)).mean())
    assert diff_px > 0.5
    p1, d = panel()
    d.text((10, 8), "noise deterministic seed", fill=(255, 255, 255), font=font(17, True))
    p1.paste(tex_img(a).resize((160, 160)), (15, 50))
    p1.paste(tex_img(b).resize((160, 160)), (205, 50))
    d.text((15, 220), f"seed7 {ha}", fill=(180, 255, 180), font=font(14))
    d.text((205, 220), f"seed7 again {ha}", fill=(180, 255, 180), font=font(14))
    d.text((15, 248), f"seed8 differs in {diff_px:.1%} of bytes", fill=(255, 200, 150), font=font(14))

    # row2 noise range: full ramp used, min<40 max>215 (named test), histogram
    vals = np.frombuffer(a.data, np.uint8)[0::3]
    assert int(vals.min()) < 40 and int(vals.max()) > 215
    p2, d = panel()
    d.text((10, 8), "noise range (seed7 histogram)", fill=(255, 255, 255), font=font(17, True))
    hist, _ = np.histogram(vals, bins=32, range=(0, 256))
    for i, h in enumerate(hist):
        bh = int(180 * h / max(hist.max(), 1))
        d.rectangle((20 + i * 11, 230 - bh, 28 + i * 11, 230), fill=(120, 200, 255))
    d.text((15, 242), f"min={int(vals.min())} max={int(vals.max())} mean={vals.mean():.1f} (0..255 ramp)",
           fill=(255, 255, 255), font=font(14))

    # row3 tileable edges match: 2x2 tiling shows no seam; seam step <= inner
    t = noise(size=128, scale=4, seed=3, tileable=True)
    row = [t.pixel(x, 64)[0] for x in range(128)]
    seam = abs(row[0] - row[-1])
    inner = max(abs(row[i + 1] - row[i]) for i in range(127))
    assert seam <= inner + 2, (seam, inner)
    p3, d = panel()
    d.text((10, 8), "tileable edges match (2x2 tile)", fill=(255, 255, 255), font=font(17, True))
    tile = tex_img(t).resize((110, 110))
    for yy in (45, 155):
        for xx in (70, 180):
            p3.paste(tile, (xx, yy))
    d.rectangle((70, 45, 290, 265), outline=(255, 210, 80), width=2)
    d.line((180, 45, 180, 265), fill=(255, 210, 80), width=1)
    d.line((70, 155, 290, 155), fill=(255, 210, 80), width=1)
    d.text((15, 272), f"seam step={seam} <= max inner step={inner}+2", fill=(180, 255, 180), font=font(14))

    # row4 scale octaves: scale up = finer cells; octaves up = more detail energy
    lo = noise(size=160, scale=2, octaves=1, seed=5)
    hi_scale = noise(size=160, scale=10, octaves=1, seed=5)
    hi_oct = noise(size=160, scale=10, octaves=6, seed=5)
    e_lo, e_hs, e_ho = grad_energy(lo), grad_energy(hi_scale), grad_energy(hi_oct)
    assert lo.data != hi_scale.data != hi_oct.data
    assert e_hs > e_lo and e_ho > e_hs, (e_lo, e_hs, e_ho)
    p4, d = panel()
    d.text((10, 8), "noise scale octaves", fill=(255, 255, 255), font=font(17, True))
    for i, (tex, lab) in enumerate([(lo, f"s2 o1 E={e_lo:.1f}"),
                                    (hi_scale, f"s10 o1 E={e_hs:.1f}"),
                                    (hi_oct, f"s10 o6 E={e_ho:.1f}")]):
        x = 12 + i * 124
        p4.paste(tex_img(tex).resize((116, 170)), (x, 45))
        d.text((x, 225), lab, fill=(255, 255, 255), font=font(14))
    d.text((12, 255), "gradient energy rises with scale, then octaves",
           fill=(180, 220, 255), font=font(14))

    m["noise"] = {
        "seed7_sha256_12": ha, "same_seed_byte_identical": True,
        "seed8_byte_diff_fraction": round(diff_px, 4),
        "range_min": int(vals.min()), "range_max": int(vals.max()),
        "range_mean": round(float(vals.mean()), 2),
        "tileable_seam_step": seam, "tileable_max_inner_step": inner,
        "grad_energy_scale2_oct1": round(e_lo, 3),
        "grad_energy_scale10_oct1": round(e_hs, 3),
        "grad_energy_scale10_oct6": round(e_ho, 3),
    }
    return sheet([(p1, "5 noise deterministic seed"), (p2, "6 noise range"),
                  (p3, "7 tileable edges match"), (p4, "8 noise scale octaves")],
                 "WAVE16 BREADTH1  Procedural noise (isolated)",
                 PROOF / "wave16_breadth1_noise.png")


# ---------------------------------------------------------------- bezier
def plot(d, pts, box, color, width=4, bounds=None):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    x0, x1, y0, y1 = bounds or (min(xs), max(xs), min(ys), max(ys))
    sx = (box[2] - box[0]) / max(x1 - x0, 1e-9)
    sy = (box[3] - box[1]) / max(y1 - y0, 1e-9)
    s = min(sx, sy)
    def tr(p):
        return (box[0] + (p[0] - x0) * s, box[3] - (p[1] - y0) * s)
    d.line([tr(p) for p in pts], fill=color, width=width)
    return tr


def bezier_sheet(m):
    # row1 cubic midpoint: known value (3,3,2.25) marked on XY projection
    cub = cubic_bezier((0, 0, 0), (0, 4, 3), (6, 4, 3), (6, 0, 0))
    mid = cub.point(0.5)
    assert mid == (3.0, 3.0, 2.25), mid
    p1, d = panel()
    d.text((10, 8), "cubic bezier midpoint", fill=(255, 255, 255), font=font(17, True))
    tr = plot(d, cub.sample(97), (40, 60, 340, 230), (120, 200, 255), bounds=(0, 6, 0, 4))
    for cp in cub.control_points:
        x, y = tr(cp); d.ellipse((x-5, y-5, x+5, y+5), fill=(255, 120, 120))
    x, y = tr(mid); d.ellipse((x-9, y-9, x+9, y+9), outline=(255, 230, 80), width=4)
    d.text((15, 248), f"B(0.5)={mid} exactly (yellow ring)", fill=(255, 230, 120), font=font(15))

    # row2 quadratic: endpoints + midpoint (1,1,0), degree 2, pulled to control
    q = quadratic_bezier((0, 0, 0), (1, 2, 0), (2, 0, 0))
    assert q.point(0) == (0.0, 0.0, 0.0) and q.point(1) == (2.0, 0.0, 0.0)
    assert q.point(0.5) == (1.0, 1.0, 0.0) and q.degree == 2
    p2, d = panel()
    d.text((10, 8), "quadratic bezier", fill=(255, 255, 255), font=font(17, True))
    tr = plot(d, q.sample(97), (60, 60, 320, 230), (140, 255, 170))
    for cp in q.control_points:
        x, y = tr(cp); d.ellipse((x-6, y-6, x+6, y+6), fill=(255, 120, 120))
    x, y = tr(q.point(0.5)); d.ellipse((x-9, y-9, x+9, y+9), outline=(255, 230, 80), width=4)
    d.text((15, 248), "ends on curve, control pulls, B(0.5)=(1,1,0)", fill=(255, 255, 255), font=font(15))

    # row3 tangent unit: arrows all same length, |t|=1, midpoint +X
    ts = [0.0, 0.25, 0.5, 0.75, 1.0]
    tangents = [cub.tangent(t) for t in ts]
    norms = [math.sqrt(sum(v * v for v in t)) for t in tangents]
    assert all(abs(n - 1.0) < 1e-9 for n in norms), norms
    assert abs(cub.tangent(0.5)[0] - 1.0) < 1e-9
    p3, d = panel()
    d.text((10, 8), "curve tangent unit", fill=(255, 255, 255), font=font(17, True))
    tr = plot(d, cub.sample(97), (40, 70, 340, 220), (120, 200, 255))
    # scale: 1 world unit in px from transform (x span 6 -> box 300 wide, s=50ish)
    for t, tan in zip(ts, tangents):
        x, y = tr(cub.point(t))
        nxy = math.hypot(tan[0], tan[1]) or 1.0
        d.line((x, y, x + tan[0] / nxy * 55, y - tan[1] / nxy * 55), fill=(255, 230, 80), width=4)
        d.ellipse((x-4, y-4, x+4, y+4), fill=(255, 255, 255))
    d.text((15, 248), "|3D tangent|=1 at t=0,.25,.5,.75,1; arrows=XY dir",
           fill=(255, 230, 120), font=font(14))

    # row4 split preserves shape: left+right overlay original, meet at t=.4
    left, right = cub.split(0.4)
    meet = cub.point(0.4)
    assert left.end == meet and right.start == meet
    len_err = abs(left.length() + right.length() - cub.length())
    assert len_err < 0.01
    # dense shape check: split halves resampled vs original param curve
    max_dev = 0.0
    for i in range(41):
        u = i / 40
        max_dev = max(max_dev, math.dist(left.point(u), cub.point(0.4 * u)))
        max_dev = max(max_dev, math.dist(right.point(u), cub.point(0.4 + 0.6 * u)))
    assert max_dev < 1e-9, max_dev
    p4, d = panel()
    d.text((10, 8), "split preserves shape (t=0.4)", fill=(255, 255, 255), font=font(17, True))
    bnd = (0, 6, 0, 3)
    tr = plot(d, cub.sample(97), (40, 60, 340, 230), (90, 90, 110), width=9, bounds=bnd)
    plot(d, left.sample(65), (40, 60, 340, 230), (255, 150, 80), width=4, bounds=bnd)
    plot(d, right.sample(65), (40, 60, 340, 230), (120, 255, 170), width=4, bounds=bnd)
    x, y = tr(meet); d.ellipse((x-8, y-8, x+8, y+8), outline=(255, 255, 255), width=3)
    d.text((15, 248), f"orange+green on grey original; max dev={max_dev:.1e}",
           fill=(255, 255, 255), font=font(14))

    m["bezier"] = {
        "cubic_midpoint": list(mid),
        "quadratic_midpoint": list(q.point(0.5)), "quadratic_degree": q.degree,
        "tangent_norms": [round(n, 9) for n in norms],
        "tangent_midpoint": [round(v, 9) for v in cub.tangent(0.5)],
        "split_meet_point": [round(v, 6) for v in meet],
        "split_length_error": round(len_err, 9),
        "split_max_shape_deviation": max_dev,
    }
    return sheet([(p1, "9 cubic bezier midpoint"), (p2, "10 quadratic bezier"),
                  (p3, "11 curve tangent unit"), (p4, "12 split preserves shape")],
                 "WAVE16 BREADTH1  Bezier curves (isolated, XY projection)",
                 PROOF / "wave16_breadth1_bezier.png")


ROWS = [
    ("Light color / kelvin", "kelvin to rgb", "kelvin_to_rgb", "test_bad_kelvin_explains"),
    ("Light color / kelvin", "warm redder than cool", "kelvin_to_rgb", "test_warm_is_redder_than_cool"),
    ("Light color / kelvin", "daylight near white", "kelvin_to_rgb", "test_daylight_near_white_and_hex"),
    ("Light color / kelvin", "linear vs srgb", "kelvin_to_linear_rgb/_srgb_to_linear", "test_linear_is_darker_than_srgb"),
    ("Procedural noise", "noise deterministic seed", "noise", "test_noise_deterministic_seeded_and_ranged"),
    ("Procedural noise", "noise range", "noise", "test_noise_deterministic_seeded_and_ranged"),
    ("Procedural noise", "tileable edges match", "noise(tileable=True)", "test_noise_tileable_edges_match"),
    ("Procedural noise", "noise scale octaves", "noise(scale,octaves)", "test_noise_deterministic_seeded_and_ranged"),
    ("Bezier curves", "cubic bezier midpoint", "cubic_bezier", "test_cubic_midpoint_known_value"),
    ("Bezier curves", "quadratic bezier", "quadratic_bezier", "test_endpoints_and_midpoint_quadratic"),
    ("Bezier curves", "curve tangent unit", "BezierCurve.tangent", "test_tangent_is_unit_and_points_along_curve"),
    ("Bezier curves", "split preserves shape", "BezierCurve.split", "test_split_meets_and_preserves_shape"),
]


def main():
    t0 = time.time()
    PROOF.mkdir(exist_ok=True)
    m = {}
    files = {"kelvin": kelvin_sheet(m), "noise": noise_sheet(m),
             "bezier": bezier_sheet(m)}
    # contact sheet: stack the three sheets scaled
    imgs = [Image.open(files[k]) for k in ("kelvin", "noise", "bezier")]
    w = 900
    scaled = [im.resize((w, int(im.height * w / im.width))) for im in imgs]
    contact = Image.new("RGB", (w, sum(i.height for i in scaled)), BG)
    y = 0
    for im in scaled:
        contact.paste(im, (0, y)); y += im.height
    contact_path = PROOF / "wave16_breadth1_contact.png"
    contact.save(contact_path)
    files["contact"] = str(contact_path)
    out = {
        "wave": "wave16_breadth1",
        "rows_candidate_flip": [
            {"parent": p, "row": r, "api": a, "named_test": t,
             "prior_status": "API+TEST, NO INSPECTED PROOF"}
            for p, r, a, t in ROWS],
        "row_count": len(ROWS),
        "metrics": m, "files": files,
        "checks_all_true": True,
        "seconds": round(time.time() - t0, 2),
        "note": "Candidates only; CHECKLIST-FINAL not edited. Recount decides.",
    }
    (PROOF / "wave16_breadth1.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
