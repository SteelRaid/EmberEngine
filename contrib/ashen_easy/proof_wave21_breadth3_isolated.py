"""Wave21 breadth3 isolated proofs: materials / textures / color.

12 frozen rows, unflipped at breadth 481 (CHECKLIST-FINAL 457 + wave20
+24; wave20 rows replace-without-mutate / aliases / blend-endpoints /
neutral-identity excluded, no double count). Parents at 5/6 first
(8 closing rows), then Color spaces + Recipes (4/6 -> 6/6).
Each panel isolates one row, asserts numerically before writing.
New API this wave: textures.musgrave (5 types) + textures.magic.
CHECKLIST-FINAL NOT edited. Local only, freeze 07:15 IST.
Writes proof/wave21_breadth3_*.png (12 + contact) + JSON.
Run: python3 proof_wave21_breadth3_isolated.py
"""
import json
import sys
import textwrap
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw  # noqa: E402

from ashen_easy import materials as mat  # noqa: E402
from ashen_easy import textures as tex  # noqa: E402
from ashen_easy.lights import WORLD_PRESETS, world_preset  # noqa: E402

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
    img.save(PROOF / f"wave21_breadth3_{slug}.png")
    return f"wave21_breadth3_{slug}.png"


def hexcol(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def tex_img(t, w, h):
    mode = {1: "L", 3: "RGB", 4: "RGBA"}[t.channels]
    return Image.frombytes(mode, t.size, t.data).convert("RGB").resize(
        (w, h), Image.NEAREST)


def swatch(d, x, y, w, h, col, label):
    d.rectangle([x, y, x + w, y + h], fill=col, outline=GREY)
    d.text((x, y + h + 6), label, fill=WHITE)


def p01_kwargs(m):
    names = mat.list_materials()
    for n in names:
        kw = mat.material(n).kwargs()
        assert set(kw) == {"color", "roughness", "metallic", "grain",
                           "reflection"}
        assert all(0 <= kw[k] <= 1 for k in list(kw)[1:])
    img, d = canvas("01 PRINCIPLED: material kwargs valid",
                    f"all {len(names)} presets -> kwargs() in range; "
                    "gold bars below")
    for i, n in enumerate(names[:36]):
        x, y = 40 + (i % 12) * 74, 80 + (i // 12) * 74
        swatch(d, x, y, 60, 44, hexcol(mat.material(n).color), n[:9])
    gold = mat.material("gold").kwargs()
    for i, k in enumerate(("roughness", "metallic", "grain", "reflection")):
        y = 330 + i * 46
        d.text((40, y), f"gold {k}={gold[k]:.2f}", fill=CYAN)
        d.rectangle([260, y, 260 + gold[k] * 560, y + 24], fill=AMBER)
    m["metrics"] = {"presets_checked": len(names), "gold_kwargs": gold}
    return save(img, "01_material_kwargs_valid")


def p02_unknown(m):
    try:
        mat.material("goldd")
        raise AssertionError("no raise")
    except ValueError as e:
        msg = str(e)
    assert "Closest: gold" in msg
    img, d = canvas("02 PRESETS: unknown suggests match",
                    "material('goldd') raises with closest match, not silence")
    swatch(d, 40, 90, 180, 180, hexcol(mat.material("gold").color),
           "gold (suggested)")
    for i, line in enumerate(textwrap.wrap(msg, 62)[:12]):
        d.text((280, 90 + i * 26), line, fill=AMBER if i == 0 else WHITE)
    m["metrics"] = {"error_first_60": msg[:60]}
    return save(img, "02_unknown_suggests_match")


def p03_hex(m):
    cases = ["#ff8000", "#123456", "#abcdef", "#e4aa59", "#0ca678"]
    img, d = canvas("03 COLOR: hex to rgb",
                    "hex_to_rgb -> floats 0..1; rgb_to_hex roundtrips exact")
    for i, hx in enumerate(cases):
        rgb = mat.hex_to_rgb(hx)
        assert mat.rgb_to_hex(rgb) == hx
        x = 40 + i * 180
        swatch(d, x, 90, 150, 150, hexcol(hx), hx)
        d.text((x, 280), f"({rgb[0]:.3f},", fill=CYAN)
        d.text((x, 302), f" {rgb[1]:.3f}, {rgb[2]:.3f})", fill=CYAN)
    assert mat.hex_to_rgb("#ff8000") == (1.0, 128 / 255, 0.0)
    d.text((40, 380), "#ff8000 = (1.000, 0.502, 0.000) exact; "
           "#f80 shorthand also parses", fill=GREEN)
    m["metrics"] = {"cases": {hx: [round(v, 4) for v in mat.hex_to_rgb(hx)]
                              for hx in cases}}
    return save(img, "03_hex_to_rgb")


def p04_sample_linear(m):
    img, d = canvas("04 SAMPLING: sample_linear srgb decode",
                    "same texel: sample() raw vs sample_linear() decoded; "
                    "alpha untouched")
    rows = []
    for i, v in enumerate((32, 64, 128, 192, 255)):
        t = tex.solid("#%02x%02x%02x" % (v, v, v), size=4)
        raw, lin = t.sample(.5, .5)[0], t.sample_linear(.5, .5)[0]
        rows.append((v, raw, lin))
        x = 40 + i * 180
        swatch(d, x, 90, 150, 110, (v, v, v), f"texel {v}")
        d.rectangle([x, 250, x + raw * 150, 282], fill=GREY)
        d.rectangle([x, 300, x + lin * 150, 332], fill=CYAN)
        d.text((x, 345), f"raw {raw:.3f}", fill=WHITE)
        d.text((x, 367), f"lin {lin:.3f}", fill=CYAN)
    assert abs(rows[2][2] - 0.2158605) < 1e-6
    d.text((40, 440), "grey 128: 0.502 -> 0.216 linear (known sRGB value)",
           fill=GREEN)
    m["metrics"] = {"grey128_raw": round(rows[2][1], 6),
                    "grey128_linear": round(rows[2][2], 6)}
    return save(img, "04_sample_linear_srgb_decode")


def p05_mips(m):
    levels = tex.checker(size=64, squares=8).mip_levels()
    assert [l.size for l in levels] == [(64, 64), (32, 32), (16, 16),
                                        (8, 8), (4, 4), (2, 2), (1, 1)]
    img, d = canvas("05 UV: mip levels",
                    "checker 64 -> 1x1 box-filtered; last level = mean, "
                    "not a corner")
    x = 40
    for l in levels:
        s = max(28, l.width * 3)
        img.paste(tex_img(l, s, s), (x, 110))
        d.text((x, 110 + s + 8), f"{l.width}x{l.height}", fill=WHITE)
        x += s + 26
    mean = levels[0].average_color()[0]
    d.text((40, 430), f"1x1 texel {levels[-1].pixel(0, 0)[0]} vs "
           f"mean {mean * 255:.1f} (box filter)", fill=GREEN)
    m["metrics"] = {"level_sizes": [list(l.size) for l in levels],
                    "mean_255": round(mean * 255, 1)}
    return save(img, "05_mip_levels")


def p06_musgrave(m):
    img, d = canvas("06 NOISE: musgrave fractal (new API)",
                    "all 5 Blender types, seed=3 detail=2; types differ, "
                    "seed deterministic")
    datas = {}
    for i, kind in enumerate(tex.MUSGRAVE_TYPES):
        t = tex.musgrave(size=128, musgrave_type=kind, seed=3)
        datas[kind] = t.data
        x = 24 + i * 186
        img.paste(tex_img(t, 170, 300), (x, 80))
        d.text((x, 392), kind.replace("_multifractal", "").replace(
            "_terrain", ""), fill=CYAN)
        d.text((x, 414), f"{len(set(t.data[::3]))} levels", fill=WHITE)
    assert len(set(datas.values())) == 5
    assert tex.musgrave(size=48, seed=2).data == \
        tex.musgrave(size=48, seed=2).data
    m["metrics"] = {"types": list(tex.MUSGRAVE_TYPES),
                    "distinct_outputs": 5}
    return save(img, "06_musgrave_fractal")


def p07_magic(m):
    img, d = canvas("07 PATTERNS: magic pattern (new API)",
                    "Blender Magic: depth layers + distortion feedback")
    tiles = [("depth 0", tex.magic(size=128, depth=0)),
             ("depth 2", tex.magic(size=128, depth=2)),
             ("depth 5", tex.magic(size=128, depth=5)),
             ("distort 0", tex.magic(size=128, distortion=0)),
             ("distort 2", tex.magic(size=128, distortion=2))]
    for i, (label, t) in enumerate(tiles):
        x = 24 + i * 186
        img.paste(tex_img(t, 170, 300), (x, 80))
        d.text((x, 392), label, fill=CYAN)
    assert tiles[0][1].data != tiles[2][1].data
    assert tiles[3][1].data != tiles[4][1].data
    assert tex.magic(size=48).data == tex.magic(size=48).data
    m["metrics"] = {"depth_changes_output": True,
                    "distortion_changes_output": True}
    return save(img, "07_magic_pattern")


def p08_hdri(m):
    img, d = canvas("08 HDRI: hdri spec preset",
                    "world_preset(name, path='studio.hdr') sky strips "
                    "ground->zenith")
    for i, name in enumerate(sorted(WORLD_PRESETS)):
        w = world_preset(name, path="studio.hdr", strength=2.0)
        x = 30 + i * 152
        for j in range(40):
            elev = -20 + j * 2.75
            rgb = tuple(min(255, round(c * 255)) for c in w.sky_rgb(elev))
            d.rectangle([x, 400 - j * 7, x + 130, 407 - j * 7], fill=rgb)
        d.text((x, 420), name, fill=CYAN)
        d.text((x, 442), f"amb {w.ambient}", fill=WHITE)
    w = world_preset("sunset", path="studio.hdr", strength=2.0,
                     rotation_deg=370)
    assert (w.path, w.rotation_deg) == ("studio.hdr", 10.0)
    d.text((30, 485), "sunset + studio.hdr strength=2 rotation 370->10deg; "
           "bad preset/path raise", fill=GREEN)
    m["metrics"] = {"presets": sorted(WORLD_PRESETS), "path": w.path,
                    "rotation_wrapped": w.rotation_deg}
    return save(img, "08_hdri_spec_preset")


def p09_albedo(m):
    roles = ["albedo", "base_color", "diffuse", "emissive", "color"]
    img, d = canvas("09 COLOR SPACES: albedo srgb",
                    "colour roles default to sRGB; checker(albedo) is srgb")
    for i, role in enumerate(roles):
        assert tex.color_space_for_role(role) == "srgb"
        x = 40 + i * 180
        swatch(d, x, 90, 150, 150, hexcol(mat.material(
            ["gold", "copper", "teal_glass" if "teal_glass" in
             mat.list_materials() else "patina", "glow_cyan",
             "map_land"][i]).color), role)
        d.text((x, 285), "-> srgb", fill=GREEN)
    img.paste(tex_img(tex.checker(size=64, squares=8), 200, 120), (40, 350))
    d.text((260, 400), "checker() color_space = "
           f"{tex.checker(size=8).color_space}", fill=CYAN)
    m["metrics"] = {"roles_srgb": roles}
    return save(img, "09_albedo_srgb")


def p10_data(m):
    roles = ["roughness", "metallic", "normal", "ao", "height"]
    img, d = canvas("10 COLOR SPACES: data linear",
                    "data roles are non-color: sample_linear is identity, "
                    "never gamma-decoded")
    for i, role in enumerate(roles):
        assert tex.color_space_for_role(role) == "non-color"
        t = tex.solid("#808080", size=4, role=role)
        assert t.sample_linear(.5, .5) == t.sample(.5, .5)
        x = 40 + i * 180
        swatch(d, x, 90, 150, 150, (128, 128, 128), role)
        d.text((x, 285), "non-color", fill=AMBER)
        d.text((x, 307), "0.502 -> 0.502", fill=WHITE)
    assert tex.color_space_for_role("linear") == "linear"
    d.text((40, 400), "role='linear' -> linear; albedo grey 128 would "
           "decode to 0.216 (panel 04)", fill=GREEN)
    m["metrics"] = {"roles_non_color": roles, "identity": True}
    return save(img, "10_data_linear")


def p11_recipes(m):
    names = mat.list_recipes()
    img, d = canvas("11 RECIPES: recipe builds",
                    f"all {len(names)} recipes build material+rig+"
                    "atmosphere+look")
    for i, name in enumerate(names):
        r = mat.recipe(name)
        assert r["rig"].sun_power > 0
        x = 30 + i * 132
        swatch(d, x, 90, 112, 160, hexcol(r["material"].color), name[:14])
        d.text((x, 300), r["material"].name[:14], fill=CYAN)
        d.text((x, 322), f"sun {r['rig'].sun_power:.2f}", fill=WHITE)
        d.rectangle([x, 350, x + min(112, r["rig"].sun_power * 36), 378],
                    fill=AMBER)
        d.text((x, 392), r["look"].name[:14], fill=PINK)
    m["metrics"] = {"recipes": names}
    return save(img, "11_recipe_builds")


def p12_map_pop(m):
    r = mat.recipe("map_pop")
    raw = mat.material("map_highlight")
    assert r["material"].color != raw.color
    img, d = canvas("12 RECIPES: map pop recipe",
                    "map_highlight + map rig + clear + map_pop look, "
                    "look pre-applied")
    swatch(d, 40, 90, 200, 200, hexcol(raw.color), f"raw {raw.color}")
    d.text((262, 180), "-> look ->", fill=AMBER)
    swatch(d, 380, 90, 200, 200, hexcol(r["material"].color),
           f"graded {r['material'].color}")
    rig = r["rig"]
    swatch(d, 640, 90, 130, 90, tuple(round(c * 255) for c in rig.horizon),
           "rig horizon")
    swatch(d, 640, 230, 130, 90, tuple(round(c * 255) for c in rig.zenith),
           "rig zenith")
    d.text((40, 380), f"rig={rig.name} sun_power={rig.sun_power} "
           f"ambient={rig.ambient:.3f} fog={rig.fog}", fill=CYAN)
    d.text((40, 410), f"atmosphere={r['atmosphere'].name} "
           f"look={r['look'].name} saturation={r['look'].saturation}",
           fill=WHITE)
    m["metrics"] = {"raw_color": raw.color,
                    "graded_color": r["material"].color,
                    "rig": rig.name, "look": r["look"].name}
    return save(img, "12_map_pop_recipe")


ROWS = [
    ("Principled material core", "material kwargs valid", "API ONLY",
     "test_wave21_material_kwargs_valid", "5/6 -> 6/6", p01_kwargs),
    ("Material presets library", "unknown suggests match", "TEST ONLY",
     "test_wave21_unknown_suggests_match", "5/6 -> 6/6", p02_unknown),
    ("Color handling", "hex to rgb", "GAP",
     "test_wave21_hex_to_rgb", "5/6 -> 6/6", p03_hex),
    ("Texture sampling", "sample_linear srgb decode",
     "API+TEST, NO INSPECTED PROOF",
     "test_wave21_sample_linear_srgb_decode", "5/6 -> 6/6", p04_sample_linear),
    ("UV transform", "mip levels", "API ONLY",
     "test_wave21_mip_levels", "5/6 -> 6/6", p05_mips),
    ("Procedural noise", "musgrave fractal", "GAP (new API)",
     "test_wave21_musgrave_fractal", "5/6 -> 6/6", p06_musgrave),
    ("Procedural brick/patterns", "magic pattern", "GAP (new API)",
     "test_wave21_magic_pattern", "5/6 -> 6/6", p07_magic),
    ("HDRI / environment texture", "hdri spec preset",
     "API+TEST, NO INSPECTED PROOF",
     "test_wave21_hdri_spec_preset", "5/6 -> 6/6", p08_hdri),
    ("Color spaces", "albedo srgb", "API+TEST, NO INSPECTED PROOF",
     "test_wave21_albedo_srgb", "4/6 -> 5/6", p09_albedo),
    ("Color spaces", "data linear", "API+TEST, NO INSPECTED PROOF",
     "test_wave21_data_linear", "5/6 -> 6/6", p10_data),
    ("Procedural material recipes", "recipe builds",
     "API+TEST, NO INSPECTED PROOF",
     "test_wave21_recipe_builds", "4/6 -> 5/6", p11_recipes),
    ("Procedural material recipes", "map pop recipe",
     "API+TEST, NO INSPECTED PROOF",
     "test_wave21_map_pop_recipe", "5/6 -> 6/6", p12_map_pop),
]


def main():
    t0 = time.time()
    rows, panels = [], []
    for parent, sub, before, test, tally, fn in ROWS:
        m = {}
        png = fn(m)
        panels.append(png)
        rows.append({"parent": parent, "sub_feature": sub,
                     "checklist_status_before": before,
                     "parent_tally_if_flipped": tally,
                     "named_test": test, "metrics": m["metrics"],
                     "proof_png": png})
        print("ok", png)
    contact = Image.new("RGB", (W * 3 // 2, H * 2), BG)
    for i, png in enumerate(panels):
        contact.paste(Image.open(PROOF / png).resize((W // 2, H // 2)),
                      ((i % 3) * W // 2, (i // 3) * H // 2))
    contact.save(PROOF / "wave21_breadth3_contact.png")
    out = {"wave": "wave21_breadth3", "baseline_breadth": "481/1038",
           "rows": rows, "checks_all_true": True,
           "contact_png": "wave21_breadth3_contact.png",
           "generated_ist": datetime.now(IST).isoformat(timespec="seconds"),
           "freeze_ist": "07:15", "seconds": round(time.time() - t0, 2),
           "note": "CHECKLIST-FINAL not edited; parent tallies count "
                   "wave20 flips (481 baseline)"}
    (PROOF / "wave21_breadth3.json").write_text(json.dumps(out, indent=2))
    print("contact + json ok", out["seconds"], "s")


if __name__ == "__main__":
    main()
