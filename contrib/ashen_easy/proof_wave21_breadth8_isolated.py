"""Wave21 breadth8 isolated proofs: compositor / passes / color.

12 frozen rows, all API+TEST, NO INSPECTED PROOF in CHECKLIST-FINAL
area 16 at breadth 481 (wave20 457+24; wave21 breadth1-3 rows are
units/camera-lights/materials, no overlap, no double count).
Alpha over / keying closes 4/6 -> 6/6; glare 2->5/6, grade 2->5/6,
vignette 3->4/6, defocus 4->5/6, pipeline 3->4/6, color mgmt 3->4/6.
Each panel renders the real comp() output, asserts numerically first.
Existing API only (compositor.py + textures srgb helpers), no shared
file edited. CHECKLIST-FINAL NOT edited. Local only, freeze 07:40 IST.
Writes proof/wave21_breadth8_*.png (12 + contact) + JSON.
Run: python3 proof_wave21_breadth8_isolated.py
"""
import json
import sys
import textwrap
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw  # noqa: E402

from ashen_easy import compositor as c  # noqa: E402
from ashen_easy.textures import linear_to_srgb, srgb_to_linear  # noqa: E402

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
    img.save(PROOF / f"wave21_breadth8_{slug}.png")
    return f"wave21_breadth8_{slug}.png"


def solid(h, w, px):
    return [[list(px) for _ in range(w)] for _ in range(h)]


def centre(h=31, w=31, bg=(0.0, 0.0, 0.0), fg=(1.0, 1.0, 1.0)):
    img = solid(h, w, bg)
    for y in range(h // 2 - 2, h // 2 + 3):      # 5x5 bright disc
        for x in range(w // 2 - 2, w // 2 + 3):
            img[y][x] = list(fg)
    return img


def tile(img, d, data, x, y, size, label, alpha=False, gain=1.0):
    """Paste a float HxWx3/4 list scaled NEAREST; alpha=True shows alpha."""
    h, w = len(data), len(data[0])
    small = Image.new("RGB", (w, h))
    small.putdata([tuple(max(0, min(255, round(
        (px[3] if alpha and len(px) > 3 else px[i] * gain) * 255)))
        for i in range(3)) for row in data for px in row])
    img.paste(small.resize((size, size), Image.NEAREST), (x, y))
    d.rectangle([x, y, x + size, y + size], outline=GREY)
    d.text((x, y + size + 8), label, fill=CYAN)


def swatch(d, x, y, w, h, col, label):
    d.rectangle([x, y, x + w, y + h], fill=col, outline=GREY)
    d.text((x, y + h + 6), label, fill=WHITE)


def grey(v):
    return (round(v * 255),) * 3


def p01_dark(m):
    dark = solid(31, 31, (0.2, 0.2, 0.2))
    out = c.comp(dark, c.glare(strength=1.0, radius=4, threshold=0.6,
                               soft_knee=0.1))
    assert all(abs(v - 0.2) < 1e-9 for r in out for px in r for v in px)
    glow = c.comp(centre(), c.glare(strength=1.0, radius=4, threshold=0.6))
    assert glow[15][19][0] > 0
    img, d = canvas("01 GLARE: dark no glow",
                    "0.2 grey < threshold 0.6: output identical; "
                    "bright centre control glows")
    tile(img, d, dark, 40, 90, 260, "input 0.2")
    tile(img, d, out, 350, 90, 260, "glare out = 0.2 exact")
    tile(img, d, glow, 660, 90, 260, "control bright glows (x4 view)", gain=4)
    d.text((40, 430), "max |out-0.2| < 1e-9 all 961 px; control "
           f"neighbour {glow[15][19][0]:.3f} > 0", fill=GREEN)
    m["metrics"] = {"dark_value": 0.2, "threshold": 0.6,
                    "control_neighbour": round(glow[15][19][0], 4)}
    return save(img, "01_dark_no_glow")


def p02_strength0(m):
    img_in = centre()
    zero = c.comp(img_in, c.glare(strength=0))
    assert zero == img_in
    screen = c.comp(img_in, c.glare(strength=1, radius=3, threshold=0.5))
    add = c.comp(img_in, c.glare(strength=1, radius=3, threshold=0.5,
                                 mode="add"))
    assert add[15][15][0] > screen[15][15][0]
    img, d = canvas("02 GLARE: strength zero identity",
                    "strength=0 returns input byte-exact; strength=1 "
                    "screen vs add")
    tile(img, d, img_in, 40, 90, 260, "input centre bright")
    tile(img, d, zero, 350, 90, 260, "strength 0 = input")
    tile(img, d, add, 660, 90, 260, "strength 1 add (x4 view)", gain=4)
    d.text((40, 430), f"centre screen {screen[15][15][0]:.3f} <= 1 < "
           f"add {add[15][15][0]:.3f}", fill=GREEN)
    m["metrics"] = {"identity": True,
                    "centre_screen": round(screen[15][15][0], 4),
                    "centre_add": round(add[15][15][0], 4)}
    return save(img, "02_glare_strength_zero")


def p03_tint(m):
    out = c.comp(solid(31, 31, (0.8, 0.8, 0.8, 0.25)),
                 c.bloom(strength=0.5, radius=2, threshold=0.5,
                         tint=(1, 0, 0), mode="add"))
    centre_px = out[15][15]
    assert centre_px[0] > centre_px[1] and centre_px[3] == 0.25
    assert all(px[3] == 0.25 for r in out for px in r)
    img, d = canvas("03 GLARE: tint alpha preserved",
                    "grey 0.8 a=0.25 + red-tint bloom add: R blooms, "
                    "alpha stays 0.25")
    tile(img, d, out, 40, 90, 300, "RGB (clamped view)")
    tile(img, d, out, 400, 90, 300, "alpha channel = 0.25 grey",
         alpha=True)
    for i, (k, v) in enumerate(zip("RGBA", centre_px)):
        y = 120 + i * 60
        d.text((740, y), f"{k} {v:.3f}", fill=CYAN)
        d.rectangle([820, y, 820 + min(v, 1.6) * 70, y + 22],
                    fill=PINK if k == "R" else GREY)
    d.text((40, 460), f"centre R {centre_px[0]:.3f} > G "
           f"{centre_px[1]:.3f}; alpha 0.25 everywhere", fill=GREEN)
    m["metrics"] = {"centre_rgba": [round(v, 4) for v in centre_px]}
    return save(img, "03_tint_alpha_preserved")


def ramp(node):
    return [c.comp([[(v, v, v)]], node)[0][0][0]
            for v in (i / 20 for i in range(21))]


def plot(d, series, x0=80, y0=90, w=800, h=300):
    d.rectangle([x0, y0, x0 + w, y0 + h], outline=GREY)
    d.line([x0, y0 + h, x0 + w, y0], fill=(70, 75, 85))  # identity
    for vals, col, label in series:
        pts = [(x0 + i * w / 20, y0 + h - min(max(v, 0), 1) * h)
               for i, v in enumerate(vals)]
        d.line(pts, fill=col, width=3)
        d.text((x0 + 10, y0 + 10 + 24 * series.index((vals, col, label))),
               label, fill=col)
    d.text((x0, y0 + h + 8), "input 0 -> 1", fill=GREY)


def p04_lgg(m):
    img_in = solid(2, 2, (0.25, 0.25, 0.25))
    lift = c.comp(img_in, c.color_balance(lift=0.1))[0][0][0]
    gain = c.comp(img_in, c.color_balance(gain=(2, 1, 0.5)))[0][0]
    gamma = c.comp(img_in, c.color_balance(gamma=2.0))[0][0][0]
    assert abs(lift - 0.35) < 1e-9 and gain == [0.5, 0.25, 0.125]
    assert abs(gamma - 0.5) < 1e-9
    img, d = canvas("04 GRADE: lift gamma gain",
                    "grey ramp through each control; 0.25 swatches below")
    plot(d, [(ramp(c.color_balance(lift=0.1)), CYAN, "lift +0.1"),
             (ramp(c.color_balance(gamma=2.0)), AMBER, "gamma 2.0"),
             (ramp(c.color_balance(gain=1.5)), PINK, "gain 1.5")])
    for i, (lab, v) in enumerate([("in 0.25", 0.25), ("lift 0.35", lift),
                                  ("gamma 0.50", gamma)]):
        swatch(d, 80 + i * 200, 440, 160, 44, grey(v), lab)
    swatch(d, 680, 440, 160, 44,
           tuple(round(v * 255) for v in gain), "gain (2,1,.5)")
    m["metrics"] = {"lift_025": lift, "gamma_025": gamma, "gain_025": gain}
    return save(img, "04_lift_gamma_gain")


def p05_contrast(m):
    flat = c.comp(solid(2, 2, (0.9, 0.1, 0.1)),
                  c.color_balance(contrast=0))[0][0]
    assert flat == [0.5, 0.5, 0.5]
    steep = c.comp([[(0.25, 0.5, 0.75)]],
                   c.color_balance(contrast=2))[0][0]
    assert steep == [0.0, 0.5, 1.0]
    img, d = canvas("05 GRADE: contrast control",
                    "pivot 0.5: contrast 0 flat grey, 1 identity, 2 steep")
    plot(d, [(ramp(c.color_balance(contrast=0)), GREY, "contrast 0"),
             (ramp(c.color_balance(contrast=1)), CYAN, "contrast 1"),
             (ramp(c.color_balance(contrast=2)), PINK, "contrast 2")])
    swatch(d, 80, 440, 200, 44, (230, 26, 26), "in (0.9,0.1,0.1)")
    swatch(d, 340, 440, 200, 44, grey(0.5), "contrast 0 -> 0.5 grey")
    swatch(d, 600, 440, 200, 44, (0, 128, 255),
           "contrast 2: .25/.5/.75 -> 0/.5/1")
    m["metrics"] = {"contrast0": flat, "contrast2": steep}
    return save(img, "05_contrast_control")


def p06_unknown(m):
    try:
        c.comp(solid(2, 2, (0, 0, 0)), "blockbuster")
        raise AssertionError("no raise")
    except ValueError as e:
        msg = str(e)
    assert all(n in msg for n in c.list_presets())
    try:
        c.comp(solid(2, 2, (0, 0, 0)), [{"type": "lens_flare"}])
        raise AssertionError("no raise")
    except ValueError as e:
        node_msg = str(e)
    assert "glare" in node_msg
    img, d = canvas("06 GRADE: unknown preset choices",
                    "bad preset/node raise listing every valid choice, "
                    "not silence")
    y = 90
    for line in textwrap.wrap(msg, 78):
        d.text((40, y), line, fill=AMBER)
        y += 26
    y += 16
    for line in textwrap.wrap(node_msg, 78)[:8]:
        d.text((40, y), line, fill=WHITE)
        y += 26
    d.text((40, 490), f"{len(c.list_presets())} presets listed in error",
           fill=GREEN)
    m["metrics"] = {"presets_listed": c.list_presets(),
                    "error_first_60": msg[:60]}
    return save(img, "06_unknown_preset_choices")


def p07_vignette0(m):
    checker = [[[(x // 4 + y // 4) % 2 * 0.7 + 0.15, 0.4, 0.6, 0.7]
                for x in range(32)] for y in range(32)]
    zero = c.comp(checker, c.vignette(strength=0))
    assert zero == checker
    strong = c.comp(solid(31, 31, (0.8, 0.8, 0.8, 0.7)),
                    c.vignette(strength=0.8))
    assert strong[0][0][0] < 0.3 and abs(strong[15][15][0] - 0.8) < 1e-6
    img, d = canvas("07 VIGNETTE: strength zero",
                    "strength=0 identity on checker; 0.8 control darkens "
                    "corners only")
    tile(img, d, checker, 40, 90, 260, "input checker a=0.7")
    tile(img, d, zero, 350, 90, 260, "strength 0 = input")
    tile(img, d, strong, 660, 90, 260, "control strength 0.8")
    d.text((40, 430), f"control corner {strong[0][0][0]:.3f} < 0.3, "
           f"centre {strong[15][15][0]:.3f} = 0.8, alpha kept", fill=GREEN)
    m["metrics"] = {"identity": True,
                    "control_corner": round(strong[0][0][0], 4),
                    "control_centre": round(strong[15][15][0], 4)}
    return save(img, "07_vignette_strength_zero")


def p08_bad_depth(m):
    checker = [[[1.0] * 3 if (x + y) % 2 else [0.0] * 3
                for x in range(32)] for y in range(32)]
    msgs = []
    for fn in (lambda: c.comp(checker, c.defocus(depth=[[0.0]])),
               lambda: c.defocus(focus_range=0)):
        try:
            fn()
            raise AssertionError("no raise")
        except ValueError as e:
            msgs.append(str(e))
    depth = [[0.0 if x < 16 else 10.0 for x in range(32)]
             for _ in range(32)]
    out = c.comp(checker, c.defocus(radius=2, depth=depth, focus=0,
                                    focus_range=2))
    assert out[16][4] == checker[16][4] and out[16][27] != checker[16][27]
    img, d = canvas("08 DEFOCUS: bad depth rejected",
                    "wrong-shape depth + focus_range=0 raise; matching "
                    "depth runs")
    tile(img, d, checker, 40, 90, 260, "checker input")
    tile(img, d, out, 350, 90, 260, "good depth: left sharp, right blur")
    y = 110
    for msg in msgs:
        for line in textwrap.wrap("ValueError: " + msg, 34):
            d.text((660, y), line, fill=AMBER)
            y += 26
        y += 18
    d.text((40, 430), "focus plane pixel exact, far pixel blurred "
           f"to {out[16][27][0]:.3f}", fill=GREEN)
    m["metrics"] = {"errors": msgs, "far_pixel": round(out[16][27][0], 4)}
    return save(img, "08_bad_depth_rejected")


def p09_offset(m):
    bg = solid(5, 5, (0.0, 0.0, 0.0))
    out = c.alpha_over(solid(3, 3, (1, 1, 1)), bg, offset=(3, -1))
    assert out[0][4] == [1.0, 1.0, 1.0] and out[0][2] == [0.0, 0.0, 0.0]
    assert len(out[0][0]) == 3
    fully = c.alpha_over(solid(2, 2, (1, 1, 1, 1)), bg, offset=(99, 0))
    assert fully[0][0] == [0.0, 0.0, 0.0, 1.0]
    img, d = canvas("09 ALPHA OVER: offset clips",
                    "3x3 white fg at offset (3,-1) on 5x5 black: only "
                    "overlap lands")
    tile(img, d, solid(3, 3, (1, 1, 1)), 40, 90, 200, "fg 3x3 white")
    tile(img, d, bg, 300, 90, 200, "bg 5x5 black")
    tile(img, d, out, 560, 90, 340, "out: clipped to 2 rows x 2 cols")
    d.text((40, 480), "offset (99,0) fully off-canvas -> bg unchanged; "
           "rgb stays rgb", fill=GREEN)
    m["metrics"] = {"landed": "rows0-1 cols3-4", "fully_off_bg": True}
    return save(img, "09_offset_clips")


def p10_premult(m):
    bg = solid(2, 2, (0.0, 0.0, 0.0, 0.0))
    prem = c.alpha_over(solid(2, 2, (0.5, 0, 0, 0.5)), bg,
                        premultiplied=True)[0][0]
    straight = c.alpha_over(solid(2, 2, (0.5, 0, 0, 0.5)), bg)[0][0]
    assert prem == [1.0, 0.0, 0.0, 0.5] and straight == [0.5, 0.0, 0.0, 0.5]
    img, d = canvas("10 ALPHA OVER: premultiplied background",
                    "stored (0.5,0,0,a=0.5) over transparent bg: "
                    "premult un-divides")
    swatch(d, 40, 110, 240, 200, (128, 0, 0), "stored fg rgb=0.5 a=0.5")
    swatch(d, 360, 110, 240, 200, (255, 0, 0),
           "premultiplied -> (1,0,0,0.5)")
    swatch(d, 680, 110, 240, 200, (128, 0, 0),
           "straight -> (0.5,0,0,0.5)")
    d.text((40, 400), "same stored pixel, flag decides: premult red is "
           "full-strength at half alpha", fill=GREEN)
    m["metrics"] = {"premultiplied": prem, "straight": straight}
    return save(img, "10_premultiplied_background")


def p11_dict(m):
    img_in = centre()
    spec = [{"type": "glare", "strength": 0.6, "radius": 3},
            {"vignette": {"strength": 0.4}}, "clean"]
    a = c.comp(img_in, spec)
    b = c.comp(img_in, [c.glare(strength=0.6, radius=3),
                        c.vignette(strength=0.4)])
    assert a == b and a != img_in
    assert isinstance(c.parse_node({"type": "glare", "strength": 0.6}),
                      c.Glare)
    img, d = canvas("11 PIPELINE: dict node specs",
                    "dict chain == node-object chain, pixel exact")
    tile(img, d, a, 40, 90, 300, "dict specs out (x4 view)", gain=4)
    tile(img, d, b, 400, 90, 300, "node objects (identical, x4)", gain=4)
    y = 110
    for line in ('{"type": "glare", "strength": 0.6,',
                 ' "radius": 3},', '{"vignette": {"strength": 0.4}},',
                 '"clean"'):
        d.text((740, y), line, fill=AMBER)
        y += 30
    d.text((40, 460), f"neighbour glow {a[15][18][0]:.3f} > 0; "
           "parse_node(dict) -> Glare", fill=GREEN)
    m["metrics"] = {"dict_equals_nodes": True,
                    "neighbour": round(a[15][18][0], 4)}
    return save(img, "11_dict_node_specs")


def p12_srgb(m):
    vals = [i / 20 for i in range(21)]
    lin = [srgb_to_linear(v) for v in vals]
    assert abs(srgb_to_linear(128 / 255) - 0.2158605) < 1e-6
    assert all(abs(linear_to_srgb(srgb_to_linear(v)) - v) < 1e-6
               for v in (0.0, 0.02, 0.25, 0.75, 1.0))
    img, d = canvas("12 COLOR MGMT: srgb linear convert",
                    "sRGB -> linear curve (below identity), roundtrip exact")
    plot(d, [(lin, CYAN, "srgb_to_linear"),
             ([linear_to_srgb(v) for v in vals], AMBER, "linear_to_srgb")])
    for i, v in enumerate((0.25, 0.5, 0.75)):
        swatch(d, 80 + i * 260, 440, 200, 44, grey(v),
               f"sRGB {v} -> linear {srgb_to_linear(v):.3f}")
    m["metrics"] = {"grey128_linear": round(srgb_to_linear(128 / 255), 6),
                    "half_linear": round(srgb_to_linear(0.5), 6),
                    "roundtrip_exact": True}
    return save(img, "12_srgb_linear_convert")


ROWS = [
    ("Compositor glare/bloom", "dark no glow", "2/6 -> 3/6",
     "test_wave21_dark_no_glow", p01_dark),
    ("Compositor glare/bloom", "strength zero identity", "3/6 -> 4/6",
     "test_wave21_glare_strength_zero_identity", p02_strength0),
    ("Compositor glare/bloom", "tint alpha preserved", "4/6 -> 5/6",
     "test_wave21_tint_alpha_preserved", p03_tint),
    ("Color balance / grade", "lift gamma gain", "2/6 -> 3/6",
     "test_wave21_lift_gamma_gain", p04_lgg),
    ("Color balance / grade", "contrast control", "3/6 -> 4/6",
     "test_wave21_contrast_control", p05_contrast),
    ("Color balance / grade", "unknown preset choices", "4/6 -> 5/6",
     "test_wave21_unknown_preset_choices", p06_unknown),
    ("Vignette / lens effects", "vignette strength zero", "3/6 -> 4/6",
     "test_wave21_vignette_strength_zero", p07_vignette0),
    ("Defocus compositor", "bad depth rejected", "4/6 -> 5/6",
     "test_wave21_bad_depth_rejected", p08_bad_depth),
    ("Alpha over / keying", "offset clips", "4/6 -> 5/6",
     "test_wave21_offset_clips", p09_offset),
    ("Alpha over / keying", "premultiplied background", "5/6 -> 6/6 DONE",
     "test_wave21_premultiplied_background", p10_premult),
    ("Compositor pipeline code", "dict node specs", "3/6 -> 4/6",
     "test_wave21_dict_node_specs", p11_dict),
    ("Color management", "srgb linear convert", "3/6 -> 4/6",
     "test_wave21_srgb_linear_convert", p12_srgb),
]


def main():
    t0 = time.time()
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
    contact.save(PROOF / "wave21_breadth8_contact.png")
    out = {"wave": "wave21_breadth8", "baseline_breadth": "481/1038",
           "rows": rows, "checks_all_true": True,
           "contact_png": "wave21_breadth8_contact.png",
           "generated_ist": datetime.now(IST).isoformat(timespec="seconds"),
           "freeze_ist": "07:40", "seconds": round(time.time() - t0, 2),
           "note": "CHECKLIST-FINAL not edited; existing API only, "
                   "no shared file edited"}
    (PROOF / "wave21_breadth8.json").write_text(json.dumps(out, indent=2))
    print("contact + json ok", out["seconds"], "s")


if __name__ == "__main__":
    main()
