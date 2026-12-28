"""Wave23 Lights&World + Materials isolated proofs: 12 rows.

All 12 were API+TEST, NO INSPECTED PROOF in CHECKLIST-FINAL and none
appear in wave20/21/22 proof JSONs on disk (checked 2026-12-28).
Baseline breadth 608/1038, advanced 101/120 (wave22 checkpoint);
this wave claims breadth only: 608 -> 620 if adjudicated.
Each panel isolates one row, asserts numerically against the real API
before drawing, and draws the measured values / actual colours.
Existing API only. CHECKLIST-FINAL NOT edited. Local only, no push.
Writes proof/wave23_lights_materials_*.png (12 + contact) + JSON.
Run: python3 proof_wave23_lights_materials_isolated.py
"""
import json
import sys
import textwrap
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw  # noqa: E402

from ashen_easy import lights as L, materials as M  # noqa: E402
from ashen_easy.scene_easy import (LIGHTING_PRESETS, EasyError,  # noqa: E402
                                   EasyScene, make_scene, preset_scene)

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (16, 18, 24)
WHITE, GREY = (240, 240, 240), (150, 155, 165)
CYAN, AMBER, GREEN, PINK = (80, 200, 255), (255, 200, 80), \
    (110, 230, 140), (255, 110, 160)
W, H = 960, 540
IST = timezone(timedelta(hours=5, minutes=30))


def canvas(title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((18, 12), title, fill=WHITE)
    d.text((18, 32), subtitle, fill=GREY)
    return img, d


def save(img, slug):
    img.save(PROOF / f"wave23_lights_materials_{slug}.png")
    return f"wave23_lights_materials_{slug}.png"


def lines(d, text, x, y, fill=WHITE, width=100, dy=24):
    for line in textwrap.wrap(text, width):
        d.text((x, y), line, fill=fill)
        y += dy
    return y


def rgb255(t):
    return tuple(round(max(0.0, min(1.0, c)) * 255) for c in t[:3])


def swatch(d, x, y, w, h, col, label):
    d.rectangle([x, y, x + w, y + h], fill=col, outline=GREY)
    d.text((x, y + h + 8), label, fill=WHITE)


def sky(d, x, y, w, h, zenith, horizon, label):
    for i in range(h):
        f = i / max(1, h - 1)
        col = tuple(round((zenith[c] * (1 - f) + horizon[c] * f) * 255)
                    for c in range(3))
        d.line([x, y + i, x + w, y + i], fill=col)
    d.rectangle([x, y, x + w, y + h], outline=GREY)
    d.text((x, y + h + 8), label, fill=WHITE)


def p01_point_kelvin(m):
    warm = L.point(at=(0, 0, 3), power=40, kelvin=2700)
    cool = L.point(at=(0, 0, 3), power=40, kelvin=6500)
    assert warm.kelvin == 2700 and cool.kelvin == 6500
    assert warm.srgb[0] > warm.srgb[2], warm.srgb   # warm: red > blue
    assert cool.srgb[2] >= warm.srgb[2]
    assert warm.hex == L.kelvin_to_hex(2700)
    img, d = canvas("01 POINT LIGHT: kelvin color",
                    "point(kelvin=...) sets the lamp colour; "
                    "2700K warm vs 6500K daylight")
    swatch(d, 120, 130, 260, 220, rgb255(warm.srgb),
           f"2700K {warm.hex} srgb={tuple(round(c,3) for c in warm.srgb)}")
    swatch(d, 540, 130, 260, 220, rgb255(cool.srgb),
           f"6500K {cool.hex} srgb={tuple(round(c,3) for c in cool.srgb)}")
    d.text((60, 470), "warm R>B exact; hex == kelvin_to_hex(2700)",
           fill=GREEN)
    m["metrics"] = {"warm_hex": warm.hex, "cool_hex": cool.hex,
                    "warm_srgb": [round(c, 4) for c in warm.srgb],
                    "cool_srgb": [round(c, 4) for c in cool.srgb]}
    return save(img, "01_point_kelvin_color")


def p02_world_presets(m):
    names = sorted(L.WORLD_PRESETS)
    specs = {n: L.world_preset(n) for n in names}
    assert len(names) == 6
    assert specs["night"].ambient < specs["noon"].ambient
    assert specs["studio"].fog == 0.0
    assert len({s.horizon for s in specs.values()}) == 6
    img, d = canvas("02 WORLD / SKY / HDRI: world presets",
                    "world_preset(name) for all 6: zenith->horizon "
                    "gradient from the spec")
    for i, n in enumerate(names):
        s = specs[n]
        sky(d, 50 + (i % 3) * 300, 90 + (i // 3) * 210, 250, 140,
            s.zenith, s.horizon, f"{n} amb={s.ambient} fog={s.fog}")
    m["metrics"] = {"presets": names,
                    "ambient": {n: specs[n].ambient for n in names},
                    "fog": {n: specs[n].fog for n in names}}
    return save(img, "02_world_presets")


def p03_rig_scale_target(m):
    a = L.three_point_rig(target=(0, 0, 1), scale=2.0)
    b = L.three_point_rig(target=(10, 0, 1), scale=4.0)
    pa = {l.name: l.position for l in a.lights}
    pb = {l.name: l.position for l in b.lights}
    assert set(pa) == {"key", "fill", "rim"}
    # doubling scale doubles offset from target; target shifts all +10 x
    for n in pa:
        off_a = tuple(pa[n][i] - (0, 0, 1)[i] for i in range(3))
        off_b = tuple(pb[n][i] - (10, 0, 1)[i] for i in range(3))
        assert all(abs(off_b[i] - 2 * off_a[i]) < 1e-9 for i in range(3)), n
    img, d = canvas("03 LIGHT RIGS: rig scale target",
                    "three_point_rig(target, scale): scale=2 at origin "
                    "vs scale=4 at x=10 (top view, measured pos)")
    for rig, col, ox, oy, sc, lab in (
            (pa, CYAN, 220, 300, 55, "scale2 target(0,0,1)"),
            (pb, AMBER, 660, 300, 55, "scale4 target(10,0,1)")):
        tx = ox + (0 if col == CYAN else 0)
        d.ellipse([tx - 6, oy - 6, tx + 6, oy + 6], fill=WHITE)
        d.text((tx - 70, oy + 150), lab, fill=col)
        for n, p in rig.items():
            tgt = (0, 0, 1) if col == CYAN else (10, 0, 1)
            x = tx + (p[0] - tgt[0]) * sc / 2
            y = oy + (p[1] - tgt[1]) * sc / 2
            d.line([tx, oy, x, y], fill=GREY)
            d.ellipse([x - 14, y - 14, x + 14, y + 14], fill=col)
            d.text((x + 18, y - 6), f"{n} {tuple(round(v,1) for v in p)}",
                   fill=WHITE)
    d.text((60, 500), "every offset exactly doubles with scale", fill=GREEN)
    m["metrics"] = {"scale2": {k: list(v) for k, v in pa.items()},
                    "scale4_target10": {k: list(v) for k, v in pb.items()}}
    return save(img, "03_rig_scale_target")


def _lighting_panel(m, name, slug, title):
    p = LIGHTING_PRESETS[name]
    scene, _ = make_scene([], lighting=name)
    assert abs(scene.ambient - p["ambient"]) < 1e-9
    assert abs(scene.fog - p["fog"]) < 1e-9
    img, d = canvas(title, f"LIGHTING_PRESETS['{name}'] applied via "
                           "make_scene(lighting=...)")
    sky(d, 80, 100, 420, 280, p["zenith"], p["horizon"],
        f"{name} zenith->horizon")
    swatch(d, 580, 100, 200, 120, rgb255(p["color"]),
           f"sun colour {p['color']}")
    y = lines(d, f"direction={p['direction']} power={p['power']} "
                 f"ambient={p['ambient']} fog={p['fog']}", 580, 280)
    d.text((580, y + 10), f"scene.ambient={scene.ambient} "
                          f"scene.fog={scene.fog} (exact)", fill=GREEN)
    m["metrics"] = {"preset": name, "direction": list(p["direction"]),
                    "power": p["power"], "color": list(p["color"]),
                    "ambient": p["ambient"], "fog": p["fog"]}
    return save(img, slug)


def p04_sunset(m):
    scene, camera = preset_scene("sunset")
    assert len(scene.objects) > 1 and camera.eye is not None
    out = _lighting_panel(m, "sunset", "04_sunset_preset",
                          "04 LIGHTING PRESETS: sunset preset")
    m["metrics"]["preset_scene_objects"] = len(scene.objects)
    return out


def p05_studio(m):
    scene, camera = preset_scene("studio")
    assert len(scene.objects) > 1 and camera.eye is not None
    assert LIGHTING_PRESETS["studio"]["fog"] == 0.0
    out = _lighting_panel(m, "studio", "05_studio_preset",
                          "05 LIGHTING PRESETS: studio preset")
    m["metrics"]["preset_scene_objects"] = len(scene.objects)
    return out


def p06_lighting_changes_sun(m):
    noon, _ = make_scene([], lighting="noon")
    sunset, _ = make_scene([], lighting="sunset")
    assert noon.sun.direction != sunset.sun.direction
    assert sunset.ambient < noon.ambient
    img, d = canvas("06 LIGHTING PRESETS: lighting changes sun",
                    "same empty scene, lighting=noon vs sunset: "
                    "sun direction + ambient both change")
    for i, (lab, sc) in enumerate((("noon", noon), ("sunset", sunset))):
        x = 180 + i * 420
        dx, dy, dz = sc.sun.direction
        d.ellipse([x - 90, 330, x + 90, 350], fill=GREY)  # ground
        sx, sy = x + dx * 180, 340 - dz * 220
        d.line([x, 340, sx, sy], fill=AMBER, width=4)
        d.ellipse([sx - 26, sy - 26, sx + 26, sy + 26], fill=AMBER)
        d.text((x - 90, 380), f"{lab}: dir={tuple(round(v,3) for v in sc.sun.direction)}",
               fill=WHITE)
        d.text((x - 90, 410), f"ambient={sc.ambient} fog={sc.fog}",
               fill=WHITE)
    d.text((60, 490), "directions differ; sunset ambient < noon", fill=GREEN)
    m["metrics"] = {"noon_dir": list(noon.sun.direction),
                    "sunset_dir": list(sunset.sun.direction),
                    "noon_ambient": noon.ambient,
                    "sunset_ambient": sunset.ambient}
    return save(img, "06_lighting_changes_sun")


def p07_unknown_lighting(m):
    try:
        make_scene([], lighting="sunsett")
        raise AssertionError("should have raised")
    except EasyError as e:
        msg = str(e)
    assert "sunset" in msg and "Valid lighting presets" in msg
    img, d = canvas("07 LIGHTING PRESETS: unknown lighting suggestion",
                    "lighting='sunsett' is rejected with a did-you-mean")
    y = lines(d, "input: lighting='sunsett'", 60, 110, fill=AMBER)
    y = lines(d, f"EasyError: {msg}", 60, y + 30, fill=PINK)
    d.text((60, y + 30), "suggests 'sunset' + lists all valid presets",
           fill=GREEN)
    m["metrics"] = {"error": msg}
    return save(img, "07_unknown_lighting_suggestion")


def p08_fog_color(m):
    forms = ["#e6eaec", "E6EAEC", (230, 234, 236)]
    parsed = [M.parse_color(f) for f in forms]
    assert parsed == ["#e6eaec"] * 3, parsed
    fog = M.atmosphere("fog")
    assert fog.volumetric_color == "#e6eaec"
    img, d = canvas("08 VOLUMETRIC / FOG LIGHT: fog color",
                    "atmosphere('fog').volumetric_color; parse_color "
                    "forms all normalise to it")
    swatch(d, 120, 120, 300, 220, (230, 234, 236),
           "fog volumetric_color #e6eaec")
    y = 140
    for f, p in zip(forms, parsed):
        d.text((520, y), f"parse_color({f!r}) -> {p}", fill=WHITE)
        y += 40
    d.text((60, 470), "hex / bare hex / rgb tuple -> same fog colour",
           fill=GREEN)
    m["metrics"] = {"volumetric_color": fog.volumetric_color,
                    "parsed": parsed}
    return save(img, "08_fog_color")


def p09_atmosphere_presets(m):
    names = M.list_atmospheres()
    specs = {n: M.atmosphere(n) for n in names}
    assert len(names) == 8
    assert specs["dense_fog"].fog > specs["fog"].fog > specs["clear"].fog
    img, d = canvas("09 VOLUMETRIC / FOG LIGHT: atmosphere presets",
                    "all 8 atmosphere() presets: horizon colour + "
                    "fog density bar (measured)")
    for i, n in enumerate(names):
        s = specs[n]
        x, y = 50 + (i % 4) * 230, 90 + (i // 4) * 210
        swatch(d, x, y, 180, 90, rgb255(s.horizon), f"{n} fog={s.fog}")
        d.rectangle([x, y + 125, x + 180, y + 140], outline=GREY)
        d.rectangle([x, y + 125, x + 180 * min(1.0, s.fog / 0.09), y + 140],
                    fill=CYAN)
    m["metrics"] = {"presets": names,
                    "fog": {n: specs[n].fog for n in names}}
    return save(img, "09_atmosphere_presets")


def p10_with_fog_keeps_sky(m):
    rig = M.light_rig("noon")
    kept = rig.with_fog("fog")                 # sky=False default
    adopted = rig.with_fog("fog", sky=True)
    assert kept.fog == M.atmosphere("fog").fog != rig.fog
    assert kept.horizon == rig.horizon and kept.zenith == rig.zenith
    assert adopted.horizon == M.atmosphere("fog").horizon
    img, d = canvas("10 VOLUMETRIC / FOG LIGHT: with_fog keeps sky",
                    "light_rig('noon').with_fog('fog'): fog changes, "
                    "sky kept unless sky=True")
    sky(d, 60, 110, 240, 200, rig.zenith, rig.horizon,
        f"orig fog={rig.fog}")
    sky(d, 360, 110, 240, 200, kept.zenith, kept.horizon,
        f"with_fog fog={kept.fog} sky SAME")
    sky(d, 660, 110, 240, 200, adopted.zenith, adopted.horizon,
        f"sky=True fog={adopted.fog} sky adopted")
    d.text((60, 430), "horizon/zenith identical by default; "
                      "adopted only with sky=True", fill=GREEN)
    m["metrics"] = {"rig_fog": rig.fog, "kept_fog": kept.fog,
                    "kept_horizon": list(kept.horizon),
                    "adopted_horizon": list(adopted.horizon)}
    return save(img, "10_with_fog_keeps_sky")


def p11_warm_cool_noir(m):
    grey = "#808080"
    warm = M.hex_to_rgb(M.look("warm").apply_to_color(grey))
    cool = M.hex_to_rgb(M.look("cool").apply_to_color(grey))
    orig = M.hex_to_rgb("#e03131")
    noir = M.hex_to_rgb(M.look("noir").apply_to_color("#e03131"))
    assert warm[0] > warm[2] and cool[2] > cool[0]
    assert max(noir) - min(noir) < max(orig) - min(orig)
    img, d = canvas("11 ATMOSPHERE & LOOKS: warm cool noir",
                    "look(name).apply_to_color: warm/cool on grey, "
                    "noir desaturates red")
    for i, (lab, col) in enumerate((
            ("warm #808080", warm), ("cool #808080", cool),
            ("orig #e03131", orig), ("noir #e03131", noir))):
        swatch(d, 60 + i * 230, 130, 180, 200, rgb255(col),
               f"{lab} -> {tuple(round(c,3) for c in col)}")
    d.text((60, 450), "warm R>B, cool B>R, noir channel spread shrinks",
           fill=GREEN)
    m["metrics"] = {"warm": [round(c, 4) for c in warm],
                    "cool": [round(c, 4) for c in cool],
                    "noir": [round(c, 4) for c in noir],
                    "orig_spread": round(max(orig) - min(orig), 4),
                    "noir_spread": round(max(noir) - min(noir), 4)}
    return save(img, "11_warm_cool_noir")


def p12_look_validation(m):
    errors = []
    for bad in (lambda: M.look("warm", temperature=2.0),
                lambda: M.look("sepia_plus"),
                lambda: M.look("warmm")):
        try:
            bad()
            raise AssertionError("should have raised")
        except ValueError as e:
            errors.append(str(e))
    assert "warm" in errors[2]  # closest-match suggestion
    img, d = canvas("12 ATMOSPHERE & LOOKS: look validation",
                    "bad temperature / unknown look rejected with "
                    "explanation")
    y = 110
    for lab, e in zip(("look('warm', temperature=2.0)",
                       "look('sepia_plus')", "look('warmm')"), errors):
        y = lines(d, f"{lab} -> ValueError: {e}", 60, y, fill=PINK)
        y += 26
    d.text((60, y + 10), "all 3 rejected; typo suggests 'warm'",
           fill=GREEN)
    m["metrics"] = {"errors": errors}
    return save(img, "12_look_validation")


ROWS = [
    ("Point light", "kelvin color", "3/6 -> 4/6",
     "test_wave23_point_kelvin_color", p01_point_kelvin),
    ("World / sky / HDRI", "world presets", "4/6 -> 5/6",
     "test_wave23_world_presets", p02_world_presets),
    ("Light rigs", "rig scale target", "3/6 -> 4/6",
     "test_wave23_rig_scale_target", p03_rig_scale_target),
    ("Lighting presets", "sunset preset", "0/6 -> 1/6",
     "test_wave23_sunset_preset", p04_sunset),
    ("Lighting presets", "studio preset", "1/6 -> 2/6",
     "test_wave23_studio_preset", p05_studio),
    ("Lighting presets", "lighting changes sun", "2/6 -> 3/6",
     "test_wave23_lighting_changes_sun", p06_lighting_changes_sun),
    ("Lighting presets", "unknown lighting suggestion", "3/6 -> 4/6",
     "test_wave23_unknown_lighting_suggestion", p07_unknown_lighting),
    ("Volumetric light / fog light", "fog color", "0/6 -> 1/6",
     "test_wave23_fog_color", p08_fog_color),
    ("Volumetric light / fog light", "atmosphere presets", "1/6 -> 2/6",
     "test_wave23_atmosphere_presets", p09_atmosphere_presets),
    ("Volumetric light / fog light", "with_fog keeps sky", "2/6 -> 3/6",
     "test_wave23_with_fog_keeps_sky", p10_with_fog_keeps_sky),
    ("Atmosphere & looks on material", "warm cool noir", "1/6 -> 2/6",
     "test_wave23_warm_cool_noir", p11_warm_cool_noir),
    ("Atmosphere & looks on material", "look validation", "2/6 -> 3/6",
     "test_wave23_look_validation", p12_look_validation),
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
    contact.save(PROOF / "wave23_lights_materials_contact.png")
    out = {"wave": "wave23_lights_materials",
           "area": "3 Lights & World + 4 Materials (remaining)",
           "baseline_breadth": "608/1038", "baseline_advanced": "101/120",
           "breadth_if_flipped": "620/1038",
           "rows": rows, "row_count": len(rows),
           "checks_all_true": True,
           "contact_png": "wave23_lights_materials_contact.png",
           "generated_ist": datetime.now(IST).isoformat(timespec="seconds"),
           "seconds": round(time.time() - t0, 2),
           "note": "CHECKLIST-FINAL not edited; existing API only; "
                   "no overlap with wave20/21/22 proof JSONs; no push"}
    (PROOF / "wave23_lights_materials.json").write_text(
        json.dumps(out, indent=2))
    print("contact + json ok", out["seconds"], "s")


if __name__ == "__main__":
    main()
