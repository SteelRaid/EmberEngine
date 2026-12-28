"""Wave20 breadth2 isolated proofs: sun / area-spot / materials-looks.

12 rows API+TEST, NO INSPECTED PROOF in CHECKLIST-FINAL (checked
already-PASS first; named tests absent from wave14/16/17/18/19 breadth
proofs). Each proof isolates one row, asserts numerically before
writing, writes one labelled PNG. CHECKLIST-FINAL NOT edited.
Local only. Freeze: heavy work before 07:15 IST (in JSON).
Writes proof/wave20_breadth2_*.png (12 + contact) + JSON.
Run: python proof_wave20_breadth2_isolated.py
"""
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw  # noqa: E402

import ashen_easy.materials as mat  # noqa: E402
from ashen_easy.lights import SunLight, area, point, spot, sun  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (16, 18, 24)
WHITE, GREY = (240, 240, 240), (150, 155, 165)
CYAN, AMBER, PINK, GREEN, RED = ((80, 200, 255), (255, 200, 80),
                                 (255, 110, 160), (110, 230, 140),
                                 (255, 90, 90))
W, H = 960, 540
IST = timezone(timedelta(hours=5, minutes=30))


def canvas(title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((18, 12), title, fill=WHITE)
    d.text((18, 32), subtitle, fill=GREY)
    return img, d


def save(img, slug):
    path = PROOF / f"wave20_breadth2_{slug}.png"
    img.save(path)
    return path.name


def bars(d, rows, x=70, y0=130, dy=84, scale=6.0):
    for i, (label, val, col) in enumerate(rows):
        y = y0 + i * dy
        d.text((x, y - 26), label, fill=col)
        d.rectangle([x, y, x + max(2, val * scale), y + 36], fill=col)


def hexcol(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


# ---------------------------------------------------------------------- sun
def s1_sun_from_angles(m):
    top = SunLight.from_angles(0, 90)
    assert abs(top.direction[2] - 1.0) < 1e-9
    low = SunLight.from_angles(0, 0)
    assert abs(low.direction[2]) < 1e-9
    for az, el in ((0, 90), (45, 30), (180, 10), (270, 60)):
        d = SunLight.from_angles(az, el).direction
        assert abs(math.sqrt(sum(v * v for v in d)) - 1.0) < 1e-9
    img, d = canvas("S1 SUN: from_angles(azimuth, elevation)",
                    "elevation 90 = straight up; every direction unit length")
    for i, el in enumerate((0, 30, 60, 90)):
        s = SunLight.from_angles(0, el)
        cx, cy = 140 + i * 220, 400
        x = cx + s.direction[1] * 220
        y = cy - s.direction[2] * 220
        d.line((cx, cy, x, y), fill=AMBER, width=5)
        d.ellipse((x - 16, y - 16, x + 16, y + 16), fill=AMBER)
        d.line((cx - 70, cy, cx + 90, cy), fill=GREY, width=2)
        d.text((cx - 40, cy + 22), f"elev {el}deg z={s.direction[2]:.2f}",
               fill=WHITE)
    m["metrics"] = {"top_direction": [round(v, 6) for v in top.direction],
                    "horizon_z": round(low.direction[2], 6),
                    "unit_length_checked": 4}
    return save(img, "s1_sun_from_angles")


def s2_sun_at_time(m):
    noon, dusk = SunLight.at_time(12), SunLight.at_time(17.8)
    assert noon.direction[2] > dusk.direction[2]
    assert dusk.kelvin < noon.kelvin and dusk.power < noon.power
    hours = (8, 10, 12, 15, 17.8)
    suns = [SunLight.at_time(h) for h in hours]
    img, d = canvas("S2 SUN: at_time(hour) noon vs dusk",
                    "same sun; only the hour changes height, kelvin, power")
    for i, (h, s) in enumerate(zip(hours, suns)):
        cx = 120 + i * 185
        y = 420 - s.direction[2] * 300
        d.ellipse((cx - 30, y - 30, cx + 30, y + 30), fill=AMBER)
        d.line((40, 450, 920, 450), fill=GREY, width=2)
        d.text((cx - 52, 465), f"{h}h z={s.direction[2]:.2f}", fill=WHITE)
        d.text((cx - 52, y - 58), f"{s.kelvin}K p={s.power:.2f}", fill=CYAN)
    m["metrics"] = {"noon": {"z": round(noon.direction[2], 4),
                             "kelvin": noon.kelvin, "power": noon.power},
                    "dusk_17p8": {"z": round(dusk.direction[2], 4),
                                  "kelvin": dusk.kelvin, "power": dusk.power}}
    return save(img, "s2_sun_at_time_of_day")


def s3_irradiance_uses_normal(m):
    s = sun(direction=(0, 0, 1), power=2)
    facing = s.irradiance_at(normal=(0, 0, 1))
    away = s.irradiance_at(normal=(0, 0, -1))
    side = s.irradiance_at(normal=(1, 0, 0))
    off = s.replace(enabled=False).irradiance_at()
    assert facing == (2.0, 2.0, 2.0) and away == (0.0, 0.0, 0.0)
    assert side[0] < 1e-9 and off == (0, 0, 0)
    img, d = canvas("S3 SUN: irradiance uses surface normal",
                    "sun power=2 from above; only the normal rotates")
    bars(d, [("normal up (facing sun): 2.0", facing[0], GREEN),
             ("normal sideways: 0.0", side[0], AMBER),
             ("normal down (away): 0.0", away[0], RED),
             ("sun disabled: 0", off[0], GREY)], scale=300)
    m["metrics"] = {"facing": list(facing), "side": [round(v, 6) for v in side],
                    "away": list(away), "disabled": list(off)}
    return save(img, "s3_irradiance_uses_normal")


def s4_cast_shadow_toggle(m):
    off = point(cast_shadow=False)
    on = point(shadow="low")
    assert not off.shadow.enabled and on.shadow.enabled
    img, d = canvas("S4 CAST SHADOW TOGGLE: off disables shadow params",
                    "same point light; only cast_shadow / shadow preset")
    for cx, lab, enabled in ((260, "cast_shadow=False", False),
                             (700, "shadow='low'", True)):
        d.ellipse((cx - 35, 130, cx + 35, 200), fill=AMBER)
        d.rectangle((cx - 55, 300, cx + 55, 360), fill=CYAN)
        if enabled:
            d.polygon([(cx - 55, 360), (cx + 55, 360), (cx + 150, 450),
                       (cx + 20, 450)], fill=(45, 48, 60))
        d.line((cx - 160, 450, cx + 170, 450), fill=GREY, width=2)
        d.text((cx - 110, 90), lab, fill=WHITE)
        d.text((cx - 110, 478),
               f"shadow.enabled={enabled}", fill=GREEN if enabled else RED)
    m["metrics"] = {"cast_shadow_false_enabled": off.shadow.enabled,
                    "shadow_low_enabled": on.shadow.enabled,
                    "shadow_low_map_size": on.shadow.map_size}
    return save(img, "s4_cast_shadow_toggle")


# --------------------------------------------------------------- area / spot
def a1_area_size_disk(m):
    rect = area(at=(0, -4, 2), look_at=(0, 0, 1), size=(2, 1), power=60)
    disk = area(shape="disk", size=2)
    assert rect.area == 2.0 and abs(disk.area - math.pi) < 1e-9
    try:
        area(shape="triangle")
        raise AssertionError("triangle area accepted")
    except ValueError:
        pass
    img, d = canvas("A1 AREA LIGHT: size (rect 2x1) and disk shape",
                    "rect area=2.0 exact; disk size=2 area=pi; triangle raises")
    d.rectangle((120, 150, 520, 350), fill=CYAN)
    d.text((250, 235), "rect 2 x 1  area 2.0", fill=(10, 10, 10))
    d.ellipse((620, 140, 860, 380), fill=AMBER)
    d.text((660, 245), "disk d=2  area pi", fill=(10, 10, 10))
    d.text((70, 450), f"disk area {disk.area:.6f} = pi; shape='triangle' "
           "raises ValueError", fill=GREEN)
    m["metrics"] = {"rect_area": rect.area, "disk_area": round(disk.area, 6),
                    "triangle_raises": True}
    return save(img, "a1_area_size_disk")


def a2_faces_target(m):
    a = area(at=(0, -4, 2), look_at=(0, 0, 1), size=(2, 1), power=60)
    front = a.irradiance_at((0, 0, 1))[0]
    behind = a.irradiance_at((0, -10, 2))
    assert front > 0 and behind == (0.0, 0.0, 0.0)
    # direction points from position toward target
    to = tuple(t - p for t, p in zip(a.target, a.position))
    dot = sum(x * y for x, y in zip(a.direction, to))
    assert dot > 0
    img, d = canvas("A2 AREA LIGHT: faces its target",
                    "light at (0,-4,2) look_at (0,0,1); behind it is dark")
    d.rectangle((430, 180, 530, 360), fill=CYAN)
    d.text((400, 145), "area light", fill=CYAN)
    d.polygon([(530, 200), (530, 340), (850, 430), (850, 110)],
              fill=(70, 62, 30))
    d.ellipse((830, 250, 880, 300), fill=GREEN)
    d.text((790, 315), f"target lit {front:.3f}", fill=GREEN)
    d.ellipse((90, 250, 140, 300), fill=RED)
    d.text((55, 315), "behind: 0.0", fill=RED)
    m["metrics"] = {"front_irradiance": round(front, 6),
                    "behind": list(behind),
                    "direction": [round(v, 4) for v in a.direction]}
    return save(img, "a2_faces_target")


def a3_disk_area_power(m):
    # same power, bigger disk -> same total power spread over pi*r^2 area;
    # irradiance at target falls as area grows (radiance = power/area)
    small = area(shape="disk", size=1, at=(0, 0, 3), look_at=(0, 0, 0),
                 power=60)
    big = area(shape="disk", size=4, at=(0, 0, 3), look_at=(0, 0, 0),
               power=60)
    assert abs(small.area - math.pi / 4) < 1e-9
    assert abs(big.area - 4 * math.pi) < 1e-9
    assert big.area / small.area == 16.0
    img, d = canvas("A3 DISK AREA POWER: area scales with size^2",
                    "same power=60; disk size 1 vs 4 -> area x16")
    d.ellipse((180, 190, 300, 310), fill=AMBER)
    d.text((150, 340), f"size1 area {small.area:.3f}", fill=WHITE)
    d.ellipse((480, 110, 840, 470), fill=(200, 150, 70))
    d.text((560, 485), f"size4 area {big.area:.3f}  (16x, same 60 power)",
           fill=WHITE)
    m["metrics"] = {"small_area": round(small.area, 6),
                    "big_area": round(big.area, 6), "ratio": 16.0,
                    "power_both": 60.0}
    return save(img, "a3_disk_area_power")


def a4_self_aim_rejected(m):
    s = spot(at=(0, 0, 5), direction=(0, 0, -2))
    assert s.direction == (0.0, 0.0, -1.0) and s.target is None
    raised = 0
    for kw in (dict(at=(1, 1, 1), look_at=(1, 1, 1)), dict(cone_deg=270)):
        try:
            spot(**kw)
        except ValueError:
            raised += 1
    assert raised == 2
    img, d = canvas("A4 SPOT: self-aim rejected, direction normalised",
                    "look_at == position raises; cone 270 raises; dir unit")
    d.ellipse((430, 90, 530, 190), fill=AMBER)
    d.polygon([(480, 190), (330, 450), (630, 450)], fill=(70, 62, 30))
    d.text((360, 60), "spot direction (0,0,-2) -> (0,0,-1)", fill=WHITE)
    d.text((70, 485), "at==look_at raises ValueError; cone_deg=270 raises",
           fill=RED)
    m["metrics"] = {"direction": list(s.direction), "target": None,
                    "raised": raised}
    return save(img, "a4_self_aim_rejected")


# ---------------------------------------------------------- materials/looks
def t1_replace_without_mutate(m):
    gold = mat.material("gold")
    changed = gold.replace(roughness=0.9)
    assert (gold.roughness, changed.roughness) == (0.26, 0.9)
    assert changed.color == gold.color and changed is not gold
    img, d = canvas("T1 MATERIAL: replace() does not mutate original",
                    "gold.replace(roughness=0.9); gold itself stays 0.26")
    for cx, lab, rough in ((260, "gold (original)", gold.roughness),
                           (700, "changed copy", changed.roughness)):
        d.ellipse((cx - 110, 150, cx + 110, 370), fill=hexcol(gold.color))
        d.text((cx - 110, 105), lab, fill=WHITE)
        d.text((cx - 110, 400), f"roughness {rough}", fill=GREEN)
        d.rectangle((cx - 110, 435, cx - 110 + rough * 220, 465), fill=CYAN)
    m["metrics"] = {"gold_roughness": gold.roughness,
                    "changed_roughness": changed.roughness,
                    "color_kept": changed.color}
    return save(img, "t1_replace_without_mutate")


def t2_aliases_normalised(m):
    cases = [("Rose Gold", "rose_gold"), ("neon-cyan", "glow_cyan"),
             ("ALUMINUM", "aluminium")]
    for asked, want in cases:
        assert mat.material(asked).name == want
    assert mat.preset("glass").name == "clear_glass"
    assert mat.rig("golden hour").name == "sunset"
    img, d = canvas("T2 MATERIAL PRESETS: aliases normalised",
                    "case / spaces / hyphens / US spelling all resolve")
    for i, (asked, want) in enumerate(cases):
        y = 130 + i * 110
        spec = mat.material(asked)
        d.rectangle((70, y, 190, y + 70), fill=hexcol(spec.color))
        d.text((220, y + 22), f"{asked!r}  ->  {want}", fill=WHITE)
    d.text((70, 485), "preset 'glass'->clear_glass; rig 'golden hour'->sunset",
           fill=GREEN)
    m["metrics"] = {a: w for a, w in cases}
    return save(img, "t2_aliases_normalised")


def t3_blend_endpoints(m):
    a, b = mat.light_rig("sunset"), mat.light_rig("night")
    assert abs(a.blend(b, 0.0).sun_power - a.sun_power) < 1e-9
    assert abs(a.blend(b, 1.0).sun_power - b.sun_power) < 1e-9
    mid = a.blend(b, 0.5)
    assert abs(mid.ambient - (a.ambient + b.ambient) / 2) < 1e-9
    length = math.sqrt(sum(v * v for v in mid.sun_direction))
    assert abs(length - 1.0) < 1e-9
    ts = [i / 10 for i in range(11)]
    powers = [a.blend(b, t).sun_power for t in ts]
    img, d = canvas("T3 BLEND ENDPOINTS: sunset -> night rig blend",
                    "t=0 is pure sunset, t=1 pure night, mid ambient exact")
    for i, (t, p) in enumerate(zip(ts, powers)):
        x = 80 + i * 78
        h = p / a.sun_power * 280
        d.rectangle((x, 430 - h, x + 52, 430), fill=CYAN if i in (0, 10)
                    else AMBER)
        d.text((x, 445), f"{t:.1f}", fill=WHITE)
        d.text((x - 4, 415 - h), f"{p:.2f}", fill=GREY)
    d.text((70, 90), f"sun_power {a.sun_power} -> {b.sun_power}; "
           f"mid ambient {mid.ambient} exact mean", fill=GREEN)
    m["metrics"] = {"sunset_power": a.sun_power, "night_power": b.sun_power,
                    "mid_ambient": mid.ambient,
                    "mid_direction_length": round(length, 9)}
    return save(img, "t3_blend_endpoints")


def t4_neutral_identity(m):
    colors = ("#3a86ff", "#e03131", "#808080", "#2f9e44", "#f08c00")
    out = [mat.look("neutral").apply_to_color(c) for c in colors]
    assert out == list(colors)
    warm = mat.look("warm").apply_to_color("#808080")
    assert warm != "#808080"  # control: a real look does change colour
    img, d = canvas("T4 LOOKS: neutral is identity",
                    "neutral look returns every colour byte-identical")
    for i, (c, o) in enumerate(zip(colors, out)):
        x = 70 + i * 175
        d.rectangle((x, 150, x + 140, 300), fill=hexcol(c))
        d.rectangle((x, 320, x + 140, 420), fill=hexcol(o))
        d.text((x, 120), c, fill=WHITE)
        d.text((x, 435), f"-> {o}", fill=GREEN)
    d.text((70, 490), f"control: warm look changes #808080 -> {warm}",
           fill=AMBER)
    m["metrics"] = {"identity": dict(zip(colors, out)), "warm_control": warm}
    return save(img, "t4_neutral_identity")


ROWS = [
    ("Sun light", "sun from angles", "test_from_angles_and_at_time",
     s1_sun_from_angles),
    ("Sun light", "sun at time of day", "test_from_angles_and_at_time",
     s2_sun_at_time),
    ("Sun light", "irradiance uses normal", "test_irradiance_uses_normal",
     s3_irradiance_uses_normal),
    ("Sun light", "cast shadow toggle", "test_cast_shadow_off_disables_shadow",
     s4_cast_shadow_toggle),
    ("Area light", "area size disk", "test_area_faces_target_and_disk_area",
     a1_area_size_disk),
    ("Area light", "faces target", "test_area_faces_target_and_disk_area",
     a2_faces_target),
    ("Area light", "disk area power", "test_area_faces_target_and_disk_area",
     a3_disk_area_power),
    ("Spot light", "self-aim rejected",
     "test_spot_direction_and_self_aim_rejected", a4_self_aim_rejected),
    ("Principled material core", "replace without mutate",
     "test_replace_and_blend_do_not_mutate", t1_replace_without_mutate),
    ("Material presets library", "aliases normalised",
     "test_aliases_and_normalisation", t2_aliases_normalised),
    ("Color handling", "blend endpoints", "test_blend_endpoints",
     t3_blend_endpoints),
    ("Atmosphere & looks on material", "neutral identity",
     "test_neutral_is_identity", t4_neutral_identity),
]


def main():
    PROOF.mkdir(exist_ok=True)
    started = datetime.now(IST)
    t0 = time.perf_counter()
    rows, thumbs = [], []
    for parent, sub, test, fn in ROWS:
        entry = {"parent": parent, "sub_feature": sub, "named_test": test,
                 "checklist_status_before": "API+TEST, NO INSPECTED PROOF"}
        entry["proof_png"] = fn(entry)
        rows.append(entry)
        thumbs.append(Image.open(PROOF / entry["proof_png"]).resize((480, 270)))
        print(sub, "ok", entry["proof_png"], entry["metrics"])
    contact = Image.new("RGB", (480 * 3 + 32, 270 * 4 + 40), BG)
    for i, th in enumerate(thumbs):
        contact.paste(th, (8 + (i % 3) * 488, 8 + (i // 3) * 278))
    contact.save(PROOF / "wave20_breadth2_contact.png")
    finished = datetime.now(IST)
    doc = {"wave": "wave20_breadth2", "rows": rows, "row_count": len(rows),
           "already_pass_check": "all 12 API+TEST NO INSPECTED PROOF in "
           "CHECKLIST-FINAL; named tests absent from wave14/16/17/18/19 breadth",
           "contact_sheet": "wave20_breadth2_contact.png",
           "checklist_final_edited": False,
           "seconds": round(time.perf_counter() - t0, 2),
           "started_ist": started.isoformat(),
           "finished_ist": finished.isoformat(),
           "freeze_heavy_before_0715_ist": finished.hour < 7 or
           (finished.hour == 7 and finished.minute < 15),
           "checks_all_true": True}
    (PROOF / "wave20_breadth2_isolated.json").write_text(
        json.dumps(doc, indent=2))
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
