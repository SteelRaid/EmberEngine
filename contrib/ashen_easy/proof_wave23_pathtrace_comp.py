"""Wave23 light proof: pathtrace + passes/compositor/color remaining.

12 unflipped rows (CHECKLIST-FINAL areas 15/16 minus wave21 breadth8's
12 flips; asserted against proof/*breadth*.json + wave21 breadth8 JSON
in the publish repo when present). New API: Scene(world_strength=),
pathtrace.tonemap_byte/save_exr, Image.float_buffer()/metadata(),
Defocus(max_blur=), FilmGrain, Sharpen, color_management.white_balance.
Existing API proven: Glare.threshold, describe(), Node.to_dict().
Light only: one 64x36 spp2 python render + synthetic plates, no heavy
render. Writes proof/wave23_pathtrace_comp_contact.png,
proof/wave23_pathtrace_comp.exr and the report JSON to the goal
hidden_files (wave23-pathtrace-comp.json). CHECKLIST-FINAL NOT edited.
Run: python3 proof_wave23_pathtrace_comp.py
"""
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import color_management as cm  # noqa: E402
import compositor as c  # noqa: E402
import pathtrace as pt  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
REPORT = (HERE.parents[2] / "goals"
          / "ashen-engine-fork-blender-level-3d-low-ram"
          / "hidden_files" / "wave23-pathtrace-comp.json")
IST = timezone(timedelta(hours=5, minutes=30))
BG, WHITE, GREY = (16, 18, 24), (240, 240, 240), (150, 155, 165)

ROWS = [
    ("Sky / environment lighting", "world strength",
     "Scene(world_strength=)", "test_world_strength_scales_sky"),
    ("Path trace output", "tonemap byte", "pathtrace.tonemap_byte",
     "test_tonemap_byte"),
    ("Path trace output", "linear exr output", "pathtrace.save_exr",
     "test_linear_exr_output"),
    ("Path trace output", "float buffer", "Image.float_buffer",
     "test_float_buffer"),
    ("Path trace output", "render metadata", "Image.metadata",
     "test_render_metadata"),
    ("Compositor glare/bloom", "glare threshold", "Glare.threshold",
     "test_glare_threshold"),
    ("Vignette / lens effects", "film grain", "FilmGrain/film_grain",
     "test_film_grain"),
    ("Vignette / lens effects", "sharpen filter", "Sharpen/sharpen",
     "test_sharpen_filter"),
    ("Defocus compositor", "max blur", "Defocus(max_blur=)",
     "test_max_blur"),
    ("Compositor pipeline code", "describe json complete", "describe()",
     "test_describe_json_complete"),
    ("Compositor pipeline code", "node to_dict", "Node.to_dict/parse_node",
     "test_node_to_dict"),
    ("Color management", "white balance",
     "color_management.white_balance", "test_white_balance"),
]


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for root in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/"):
        if Path(root + name).exists():
            return ImageFont.truetype(root + name, size)
    return ImageFont.load_default()


def assert_not_claimed():
    mine = {(p, s) for p, s, *_ in ROWS}
    checked = []
    candidates = sorted(PROOF.glob("*breadth*.json")) + sorted(
        (HERE.parents[2] / "emberengine-publish" / "repo" / "proof")
        .glob("wave2*.json"))
    for path in candidates:
        checked.append(path.name)
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        for row in data.get("rows", []) or []:
            if not isinstance(row, dict):
                continue
            key = (row.get("parent"),
                   row.get("sub_feature") or row.get("sub")
                   or row.get("row"))
            assert key not in mine, f"{key} already in {path.name}"
    return checked


def plate(w=96, h=54):
    img = []
    for y in range(h):
        row = []
        for x in range(w):
            r = 0.15 + 0.6 * x / w
            g = 0.2 + 0.5 * y / h
            b = 0.55
            if (x - w // 2) ** 2 + (y - h // 2) ** 2 < 130:
                r, g, b = 1.0, 0.85, 0.3
            row.append([r, g, b, 1.0])
        img.append(row)
    return img


def to_pil(rows, scale=2):
    h, w = len(rows), len(rows[0])
    im = Image.new("RGB", (w, h))
    im.putdata([tuple(max(0, min(255, round(255 * v))) for v in px[:3])
                for row in rows for px in row])
    return im.resize((w * scale, h * scale), Image.NEAREST)


def main():
    t0 = time.time()
    checked = assert_not_claimed()
    metrics = {}
    panels = []  # (title, PIL image, caption lines)

    # 1 world strength: sky halves exactly; tiny render at 0.35 vs 1.0
    full = pt.Scene().sky((0, 0, 1), include_sun_disc=False)
    half = pt.Scene(world_strength=0.5).sky((0, 0, 1),
                                            include_sun_disc=False)
    assert all(abs(b - a / 2) < 1e-12 for a, b in zip(full, half))
    scene = pt.default_scene()
    scene.world_strength = 0.35
    dim = pt.render(scene, pt.Camera(), width=64, height=36, spp=2,
                    seed=3, backend="python")
    bright = pt.render(pt.default_scene(), pt.Camera(), width=64,
                       height=36, spp=2, seed=3, backend="python")
    mean = lambda im: sum(sum(px) for px in im.pixels) / len(im.pixels)
    metrics["world_strength"] = {"sky_full": full, "sky_half": half,
                                 "render_mean_dim": round(mean(dim), 4),
                                 "render_mean_full": round(mean(bright), 4)}
    assert mean(dim) < mean(bright)
    rows = [[list(dim.pixel(x, y)) if x < 32 else list(bright.pixel(x, y))
             for x in range(64)] for y in range(36)]
    panels.append(("1 world strength", to_pil(
        [[[pt.tonemap_byte(v) / 255 for v in px] for px in row]
         for row in rows], 3),
        ["left world_strength=0.35 | right 1.0 (64x36 spp2)",
         f"sky half exact; mean {mean(dim):.3f} < {mean(bright):.3f}"]))

    # 2 tonemap byte gradient
    vals = [0, 0.01, 0.18, 0.5, 1.0, 4.0, 64.0]
    bytes_ = [pt.tonemap_byte(v) for v in vals]
    assert bytes_ == sorted(bytes_) and bytes_[0] == 0 and bytes_[-2] < 255
    metrics["tonemap_byte"] = dict(zip(map(str, vals), bytes_))
    grad = [[[pt.tonemap_byte(4.0 * x / 95)] * 3 for x in range(96)]
            for _ in range(30)]
    grad = [[[v / 255 for v in px] for px in row] for row in grad]
    panels.append(("2 tonemap byte", to_pil(grad, 2),
                   [f"linear {vals}", f"-> bytes {bytes_} (HDR rolls off)"]))

    # 3 linear EXR: write bright render, read back HDR > 1 preserved
    PROOF.mkdir(exist_ok=True)
    exr_path = PROOF / "wave23_pathtrace_comp.exr"
    pt.save_exr(bright, str(exr_path))
    import passes
    chans = passes.read_exr(str(exr_path))
    hdr_max = max(float(chans[k].max()) for k in ("R", "G", "B"))
    metrics["linear_exr"] = {"file": exr_path.name,
                             "bytes": exr_path.stat().st_size,
                             "max_linear_value": round(hdr_max, 4)}
    assert hdr_max > 1.0, hdr_max
    rows = [[[pt.tonemap_byte(float(chans[k][y][x])) / 255
              for k in ("R", "G", "B")] for x in range(64)]
            for y in range(36)]
    panels.append(("3 linear exr output", to_pil(rows, 3),
                   [f"{exr_path.name} {exr_path.stat().st_size}B read back",
                    f"max linear {hdr_max:.2f} (>1 kept, no tonemap)"]))

    # 4 float buffer
    buf = bright.float_buffer()
    assert buf.typecode == "f" and len(buf) == 64 * 36 * 3
    metrics["float_buffer"] = {"typecode": buf.typecode, "len": len(buf),
                               "max": round(max(buf), 4)}
    rows = [[[buf[(y * 64 + x) * 3 + i] for i in range(3)]
             for x in range(64)] for y in range(36)]
    rows = [[[pt.tonemap_byte(v) / 255 for v in px] for px in row]
            for row in rows]
    panels.append(("4 float buffer", to_pil(rows, 3),
                   [f"array('f') len {len(buf)} = 64x36x3",
                    f"max {max(buf):.2f} HDR unclamped"]))

    # 5 render metadata
    meta = bright.metadata()
    json.dumps(meta)
    assert (meta["spp"], meta["seed"]) == (2, 3)
    metrics["render_metadata"] = meta
    im = Image.new("RGB", (192, 108), (24, 28, 38))
    d = ImageDraw.Draw(im)
    lines = [f"{k}: {v}" for k, v in meta.items()]
    for i, ln in enumerate(lines[:9]):
        d.text((6, 4 + i * 11), ln[:38], font=font(9), fill=WHITE)
    panels.append(("5 render metadata", im,
                   ["metadata() JSON-able, spp/seed/backend stamped",
                    f"{meta['width']}x{meta['height']} spp{meta['spp']} "
                    f"seed{meta['seed']} {meta['backend']}"]))

    base = plate()
    # 6 glare threshold
    low = c.comp(base, c.glare(strength=1.2, radius=4, threshold=0.3,
                               soft_knee=0.05, mode="add"))
    high = c.comp(base, c.glare(strength=1.2, radius=4, threshold=0.98,
                                soft_knee=0.0, mode="add"))
    glow = lambda im: sum(px[0] for row in im for px in row)
    metrics["glare_threshold"] = {"glow_low": round(glow(low), 1),
                                  "glow_high": round(glow(high), 1),
                                  "glow_base": round(glow(base), 1)}
    assert glow(low) > glow(base) + 5 and glow(high) < glow(low)
    panels.append(("6 glare threshold", to_pil(
        [low[y][:48] + high[y][48:] for y in range(54)], 2),
        ["left threshold 0.3 blooms | right 0.98",
         f"red sum {glow(low):.0f} vs {glow(high):.0f} (base "
         f"{glow(base):.0f})"]))

    # 7 film grain
    grain = c.comp(base, c.film_grain(amount=0.16, seed=7))
    again = c.comp(base, c.film_grain(amount=0.16, seed=7))
    assert grain == again and grain != base
    delta = [grain[y][x][0] - base[y][x][0]
             for y in range(54) for x in range(96)]
    sd = math.sqrt(sum(v * v for v in delta) / len(delta))
    metrics["film_grain"] = {"rms_delta": round(sd, 4),
                             "deterministic": True}
    panels.append(("7 film grain", to_pil(grain, 2),
                   [f"amount 0.16 seed 7, RMS delta {sd:.3f}",
                    "same seed = identical grain, alpha kept"]))

    # 8 sharpen
    sharp = c.comp(base, c.sharpen(amount=1.6, radius=1.5))
    edge = lambda im: max(abs(im[27][x + 1][0] - im[27][x][0])
                          for x in range(95))
    metrics["sharpen"] = {"edge_before": round(edge(base), 4),
                          "edge_after": round(edge(sharp), 4)}
    assert edge(sharp) > edge(base)
    panels.append(("8 sharpen filter", to_pil(sharp, 2),
                   [f"unsharp amount 1.6 radius 1.5",
                    f"disc edge step {edge(base):.2f} -> "
                    f"{edge(sharp):.2f}"]))

    # 9 max blur
    capped = c.comp(base, c.defocus(radius=20, max_blur=1.0))
    wide = c.comp(base, c.defocus(radius=20))
    assert c.Defocus(radius=20, max_blur=1.0).radius == 1.0
    metrics["max_blur"] = {"effective_radius": 1.0,
                           "centre_capped": round(capped[27][48][0], 4),
                           "centre_wide": round(wide[27][48][0], 4)}
    panels.append(("9 max blur", to_pil(
        [capped[y][:48] + wide[y][48:] for y in range(54)], 2),
        ["left radius20 max_blur1 | right radius20",
         f"centre red {capped[27][48][0]:.2f} vs {wide[27][48][0]:.2f}"]))

    # 10 describe json complete
    desc = c.describe()
    blob = json.dumps(desc)
    assert "film_grain" in desc["nodes"] and "sharpen" in desc["functions"]
    metrics["describe"] = {"nodes": len(desc["nodes"]),
                           "presets": len(desc["presets"]),
                           "functions": len(desc["functions"]),
                           "json_bytes": len(blob)}
    im = Image.new("RGB", (192, 108), (24, 28, 38))
    d = ImageDraw.Draw(im)
    for i, ln in enumerate(sorted(desc["nodes"])[:9]):
        d.text((6, 4 + i * 11), ln[:38], font=font(9), fill=WHITE)
    panels.append(("10 describe json complete", im,
                   [f"{len(desc['nodes'])} nodes, "
                    f"{len(desc['presets'])} presets, "
                    f"{len(desc['functions'])} functions",
                    f"json.dumps ok, {len(blob)} bytes"]))

    # 11 node to_dict round-trip
    specs = [n.to_dict() for n in (c.glare(strength=0.6),
                                   c.film_grain(seed=3),
                                   c.sharpen(amount=2),
                                   c.defocus(radius=9, max_blur=4))]
    assert all(c.parse_node(s).to_dict() == s for s in specs)
    metrics["node_to_dict"] = {"roundtrip": [s["type"] for s in specs]}
    im = Image.new("RGB", (192, 108), (24, 28, 38))
    d = ImageDraw.Draw(im)
    for i, s in enumerate(specs):
        d.text((6, 4 + i * 22), json.dumps(s)[:38], font=font(9),
               fill=WHITE)
        d.text((6, 15 + i * 22), "-> parse_node -> same dict",
               font=font(9), fill=(110, 230, 140))
    panels.append(("11 node to_dict", im,
                   ["glare/film_grain/sharpen/defocus dicts",
                    "parse_node(to_dict) round-trips exact"]))

    # 12 white balance swatches
    grey = (0.5, 0.5, 0.5)
    wbs = {k: cm.white_balance(grey, k) for k in (3200, 6500, 10000)}
    assert wbs[6500] == grey and wbs[3200][2] > 0.5 > wbs[3200][0]
    metrics["white_balance"] = {str(k): [round(v, 4) for v in val]
                                for k, val in wbs.items()}
    rows = []
    for y in range(54):
        k = (3200, 6500, 10000)[min(2, y // 18)]
        rows.append([list(wbs[k])] * 96)
    panels.append(("12 white balance", to_pil(rows, 2),
                   ["grey under 3200K / 6500K / 10000K corrected",
                    f"3200K->{[round(v,2) for v in wbs[3200]]} "
                    f"10000K->{[round(v,2) for v in wbs[10000]]}"]))

    # contact sheet 4x3
    pw, ph, cap = 270, 160, 44
    sheet = Image.new("RGB", (pw * 4, (ph + cap) * 3 + 30), BG)
    d = ImageDraw.Draw(sheet)
    d.text((10, 6), "Wave23 pathtrace + compositor/color - 12 rows "
           "(light proof, 64x36 spp2 max)", font=font(15, True),
           fill=WHITE)
    for i, (title, im, caps) in enumerate(panels):
        x, y = (i % 4) * pw, 30 + (i // 4) * (ph + cap)
        im = im.copy()
        im.thumbnail((pw - 12, ph - 22))
        sheet.paste(im, (x + 6, y + 20))
        d.text((x + 6, y + 3), title, font=font(12, True), fill=WHITE)
        for j, ln in enumerate(caps):
            d.text((x + 6, y + ph + 2 + j * 15), ln[:46], font=font(10),
                   fill=GREY)
    contact = PROOF / "wave23_pathtrace_comp_contact.png"
    sheet.save(contact)

    report = {
        "wave": 23, "area": "Pathtrace + Passes/Compositor/Color",
        "generated_ist": datetime.now(IST).isoformat(timespec="seconds"),
        "light_only": "one 64x36 spp2 python render x2 + synthetic "
                      "plates; no heavy render",
        "baseline_breadth": 608,
        "baseline_note": "wave22 checkpoint 608/1038; +12 candidate "
                         "=> 620 if parent adjudicates; "
                         "CHECKLIST-FINAL not edited",
        "candidate_flip_to": 620,
        "rows": [{"parent": p, "sub_feature": s, "api": a, "test": t}
                 for p, s, a, t in ROWS],
        "row_count": 12,
        "parents_closing_to_6_of_6": [
            "Path trace output (2/6 -> 6/6)",
            "Compositor glare/bloom (5/6 -> 6/6 after wave21)",
            "Vignette / lens effects (4/6 -> 6/6 after wave21)",
            "Defocus compositor (5/6 -> 6/6 after wave21)",
            "Compositor pipeline code (4/6 -> 6/6 after wave21)"],
        "parents_advancing": ["Sky / environment lighting (4/6 -> 5/6)",
                              "Color management (4/6 -> 5/6 after wave21)"],
        "remaining_after": ["ambient occlusion bounce", "light portals",
                            "color balance params", "look contrast",
                            "temporal denoise", "oidn external"],
        "checks_all_true": True,
        "metrics": metrics,
        "contact_png": f"proof/{contact.name}",
        "exr": f"proof/{exr_path.name}",
        "tests": "tests/test_wave23_pathtrace_comp.py (12 tests)",
        "already_pass_check": f"no (parent,sub) overlap in "
                              f"{len(checked)} breadth/wave2x JSONs",
        "checklist_final_edited": False,
        "elapsed_s": round(time.time() - t0, 2),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    (PROOF / "wave23_pathtrace_comp.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(f"OK 12 rows, contact={contact}, report={REPORT}, "
          f"{report['elapsed_s']}s")


if __name__ == "__main__":
    main()
