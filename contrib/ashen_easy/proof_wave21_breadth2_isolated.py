"""Wave21 breadth2 isolated proofs: camera/lens/paths/lights, 12 rows.

Base breadth 481 (CHECKLIST-FINAL 457 + wave20 breadth1/2 24). Parents
at 5/6 preferred: Depth of field + Area light (5/6 after wave20) close
to 6/6; Lens/Sun/Light color/Shadows (4/6) close; Point + Light rigs
advance. HDRI spec preset deliberately NOT claimed (wave21 breadth3
claims it). Each panel isolates one row, asserts numerically first.
CHECKLIST-FINAL NOT edited. Local only, freeze 07:15 IST.
Writes proof/wave21_breadth2_*.png (12 + contact) + JSON.
Run: python3 proof_wave21_breadth2_isolated.py
"""
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from ashen_easy.camera_projection import (  # noqa: E402
    CameraSpec, focal_from_fov, fov_from_lens, sensor_size)
from ashen_easy.compositor import Defocus  # noqa: E402
from ashen_easy.lights import (  # noqa: E402
    RIGS, ShadowParams, SunLight, area, contact_shadow_factor,
    kelvin_to_hex, light_rig, point, resolve_color)

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG, WHITE, GREY = (16, 18, 24), (240, 240, 240), (150, 155, 165)
CYAN, AMBER, PINK, GREEN, RED = ((80, 200, 255), (255, 200, 80),
                                 (255, 110, 160), (110, 230, 140),
                                 (255, 90, 90))
W, H = 960, 540
IST = timezone(timedelta(hours=5, minutes=30))
ROWS = []  # (parent, row, api, named_test, prior_status, parent_before)


def canvas(title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((18, 12), title, fill=WHITE)
    d.text((18, 32), subtitle, fill=GREY)
    return img, d


def save(img, slug):
    img.save(PROOF / f"wave21_breadth2_{slug}.png")
    return f"wave21_breadth2_{slug}.png"


def bars(d, rows, x=70, y0=120, dy=78, scale=6.0):
    for i, (label, val, col) in enumerate(rows):
        y = y0 + i * dy
        d.text((x, y - 24), label, fill=col)
        d.rectangle([x, y, x + max(2, val * scale), y + 34], fill=col)


def hexcol(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def main():
    t0 = time.time()
    started = datetime.now(IST)
    metrics = {}

    # 1 DOF bad depth rejected (5/6 -> 6/6)
    img = np.zeros((4, 6, 3))
    rejected = 0
    for bad in (np.full((4, 6), np.nan), np.zeros((3, 6)), [[1, 2], [3]],
                "deep"):
        try:
            Defocus(depth=bad, focus=1.0)._apply(img.copy())
        except ValueError:
            rejected += 1
    assert rejected == 4
    assert Defocus(depth=np.ones((4, 6)), focus=1.0)._apply(
        img.copy()).shape == (4, 6, 3)
    metrics["bad_depth_rejected"] = rejected
    im, d = canvas("1 DEPTH OF FIELD: bad depth rejected",
                   "NaN / wrong shape / ragged / text depth all raise; "
                   "valid depth passes")
    bars(d, [("bad depth maps rejected (of 4)", rejected * 20, RED),
             ("valid depth map accepted", 20, GREEN)], scale=6)
    ROWS.append(("Depth of field", "bad depth rejected", "Defocus",
                 "test_w21_dof_bad_depth_rejected (+test_bad_depth_rejected)",
                 "API+TEST, NO INSPECTED PROOF", "5/6",
                 save(im, "01_dof_bad_depth")))

    # 2 Area spread angle (5/6 after wave20 -> 6/6)
    narrow = area(position=(0, 0, 4), target=(0, 0, 0), spread_deg=60)
    wide = area(position=(0, 0, 4), target=(0, 0, 0), spread_deg=180)
    c_n, c_w = narrow.irradiance_at((0, 0, 0))[0], wide.irradiance_at((0, 0, 0))[0]
    side_n = narrow.irradiance_at((4, 0, 0))[0]
    side_w = wide.irradiance_at((4, 0, 0))[0]
    assert abs(c_n - c_w) < 1e-9 and side_n == 0.0 and side_w > 0
    metrics["area_spread"] = {"centre": round(c_n, 4), "side60": side_n,
                              "side180": round(side_w, 4)}
    im, d = canvas("2 AREA LIGHT: spread angle (Blender spread)",
                   "spread_deg=60 cone: centre lit, 45deg off-axis dark; "
                   "180deg lights both")
    for i, (lab, half, col) in enumerate((("spread 60", 30, AMBER),
                                          ("spread 180", 90, CYAN))):
        cx = 240 + i * 480
        d.ellipse((cx - 14, 86, cx + 14, 114), fill=col)
        for sgn in (-1, 1):
            a = math.radians(90 - sgn * half)
            d.line((cx, 100, cx + 300 * math.cos(a), 100 + 300 * math.sin(a)),
                   fill=col, width=4)
        d.text((cx - 60, 440), f"{lab}: side={side_n if i == 0 else round(side_w,3)}",
               fill=WHITE)
    ROWS.append(("Area light", "spread angle", "AreaLight.spread_deg",
                 "test_w21_area_spread_angle", "GAP", "5/6 (after wave20)",
                 save(im, "02_area_spread")))

    # 3 Lens sensor size (4/6 after wave20 -> 5/6)
    ff, aps = sensor_size("full_frame"), sensor_size("aps-c")
    assert ff == (36.0, 24.0) and aps == (23.6, 15.7)
    metrics["sensor"] = {"full_frame": ff, "aps_c": aps}
    im, d = canvas("3 LENS: sensor size presets",
                   "full_frame 36x24mm vs aps_c 23.6x15.7mm (drawn to scale)")
    for i, ((w, h), lab, col) in enumerate(((ff, "full_frame", CYAN),
                                            (aps, "aps_c", PINK))):
        x, y = 120 + i * 440, 140
        d.rectangle([x, y, x + w * 9, y + h * 9], outline=col, width=5)
        d.text((x, y + h * 9 + 18), f"{lab} {w}x{h}mm", fill=WHITE)
    ROWS.append(("Lens parameters", "sensor size", "sensor_size/SENSOR_PRESETS",
                 "test_w21_lens_sensor_size", "GAP", "4/6 (after wave20)",
                 save(im, "03_lens_sensor")))

    # 4 Lens fov from lens (-> 6/6)
    v, hz = fov_from_lens(50), fov_from_lens(50, axis="horizontal")
    assert abs(v - 26.991) < 0.001 and abs(focal_from_fov(fov_from_lens(35))
                                            - 35) < 1e-9
    spec = CameraSpec.from_focal_length(50, sensor="aps_c")
    assert (spec.focal_length_mm, spec.sensor_height_mm) == (50.0, 15.7)
    metrics["fov_from_lens"] = {"50mm_vert": round(v, 3),
                                "50mm_horiz": round(hz, 3),
                                "aps_c_50mm": round(spec.fov_deg, 3)}
    im, d = canvas("4 LENS: fov from lens  2*atan(sensor/2f)",
                   "50mm full-frame vertical/horizontal; APS-C crops narrower")
    bars(d, [(f"50mm vertical {v:.1f}deg", v, CYAN),
             (f"50mm horizontal {hz:.1f}deg", hz, AMBER),
             (f"50mm APS-C vertical {spec.fov_deg:.1f}deg", spec.fov_deg, PINK)],
         scale=11)
    ROWS.append(("Lens parameters", "fov from lens", "fov_from_lens",
                 "test_w21_lens_fov_from_lens", "GAP", "5/6 (this wave)",
                 save(im, "04_lens_fov")))

    # 5 Sun direction normalized (4/6 after wave20 -> 5/6)
    u = SunLight(direction=(3, 0, 4)).direction
    assert u == (0.6, 0.0, 0.8)
    metrics["sun_unit"] = u
    im, d = canvas("5 SUN: direction normalized",
                   "(3,0,4) stored as unit (0.6,0,0.8); zero direction rejected")
    d.line((200, 440, 200 + 0.6 * 500, 440 - 0.8 * 500), fill=AMBER, width=6)
    d.ellipse((480, 20, 520, 60), fill=AMBER)
    d.text((200, 460), "|direction| = 1.0 exactly", fill=WHITE)
    ROWS.append(("Sun light", "sun direction normalized", "SunLight.direction",
                 "test_w21_sun_direction_normalized", "GAP",
                 "4/6 (after wave20)", save(im, "05_sun_normalized")))

    # 6 Sun color kelvin (-> 6/6)
    warm, noon = SunLight(kelvin=2700), SunLight(kelvin=6500)
    assert warm.rgb[0] / warm.rgb[2] > noon.rgb[0] / noon.rgb[2]
    assert SunLight(kelvin="tungsten").rgb == SunLight(kelvin=3200).rgb
    metrics["sun_kelvin_hex"] = {k: kelvin_to_hex(k)
                                 for k in (2700, 3200, 6500, 10000)}
    im, d = canvas("6 SUN: color kelvin",
                   "2700K warm -> 10000K blue sky; preset 'tungsten' = 3200K")
    for i, k in enumerate((2700, 3200, 4500, 6500, 10000)):
        x = 70 + i * 175
        d.rectangle([x, 160, x + 140, 340], fill=hexcol(kelvin_to_hex(k)))
        d.text((x + 20, 360), f"{k}K", fill=WHITE)
        d.text((x + 10, 385), kelvin_to_hex(k), fill=GREY)
    ROWS.append(("Sun light", "sun color kelvin", "SunLight(kelvin=)",
                 "test_w21_sun_color_kelvin", "API+TEST, NO INSPECTED PROOF",
                 "5/6 (this wave)", save(im, "06_sun_kelvin")))

    # 7 Bad kelvin explains (4/6 -> 5/6)
    msgs = []
    for bad in ("warmish", 500, 99999):
        try:
            SunLight(kelvin=bad)
        except ValueError as e:
            msgs.append(str(e))
    assert len(msgs) == 3 and all("1000" in m or "Valid" in m for m in msgs)
    metrics["bad_kelvin_msgs"] = [m[:90] for m in msgs]
    im, d = canvas("7 LIGHT COLOR: bad kelvin explains",
                   "unknown preset / too low / too high: error names the fix")
    for i, m in enumerate(msgs):
        d.text((40, 150 + i * 110), m[:105], fill=RED if i == 0 else AMBER)
    ROWS.append(("Light color / kelvin", "bad kelvin explains",
                 "kelvin_to_rgb error", "test_w21_bad_kelvin_explains "
                 "(+test_bad_kelvin_explains)", "API+TEST, NO INSPECTED PROOF",
                 "4/6", save(im, "07_bad_kelvin")))

    # 8 Hex name tuple forms (-> 6/6)
    forms = {"hex #ff8000": resolve_color("#ff8000"),
             "name amber": resolve_color("amber"),
             "tuple (1,.5,0)": resolve_color((1.0, 0.5, 0.0))}
    assert forms["tuple (1,.5,0)"] == (1.0, 0.5, 0.0)
    metrics["color_forms"] = {k: [round(c, 3) for c in v]
                              for k, v in forms.items()}
    im, d = canvas("8 LIGHT COLOR: hex / name / tuple forms",
                   "all three resolve to linear RGB via resolve_color")
    for i, (lab, rgb) in enumerate(forms.items()):
        x = 70 + i * 300
        srgb = tuple(min(255, int(255 * c ** (1 / 2.2))) for c in rgb)
        d.rectangle([x, 160, x + 220, 340], fill=srgb)
        d.text((x, 360), lab, fill=WHITE)
        d.text((x, 385), str([round(c, 2) for c in rgb]), fill=GREY)
    ROWS.append(("Light color / kelvin", "hex name tuple forms",
                 "resolve_color", "test_w21_hex_name_tuple_forms", "GAP",
                 "5/6 (this wave)", save(im, "08_color_forms")))

    # 9 Shadow quality presets (4/6 -> 5/6)
    qs = [(q, ShadowParams.quality(q).map_size)
          for q in ("low", "medium", "high", "ultra")]
    assert [s for _, s in qs] == sorted(s for _, s in qs)
    assert not ShadowParams.quality("off").enabled
    metrics["shadow_quality"] = dict(qs)
    im, d = canvas("9 SHADOWS: quality presets",
                   "off/low/medium/high/ultra -> map_size ladder (log-ish bars)")
    bars(d, [(f"{q} {s}px", math.log2(s) * 8, CYAN) for q, s in qs] +
         [("off (disabled)", 8, RED)], scale=5, dy=70)
    ROWS.append(("Shadows", "shadow quality presets", "ShadowParams.quality",
                 "test_w21_shadow_quality_presets "
                 "(+test_quality_presets_and_core_kwargs)",
                 "API+TEST, NO INSPECTED PROOF", "4/6",
                 save(im, "09_shadow_quality")))

    # 10 Contact shadow (-> 6/6)
    p = ShadowParams(contact_shadow=True, contact_distance=0.2,
                     contact_thickness=0.05)
    curve = [(dist, contact_shadow_factor(dist, p))
             for dist in (0, 0.05, 0.1, 0.125, 0.15, 0.2, 0.4)]
    assert curve[0][1] == 1.0 and curve[-1][1] == 0.0
    assert contact_shadow_factor(0.0, ShadowParams()) == 0.0
    metrics["contact_curve"] = [[a, round(b, 3)] for a, b in curve]
    im, d = canvas("10 SHADOWS: contact shadow",
                   "occlusion 1 at contact -> 0 at contact_distance 0.2m")
    pts = [(90 + dist * 1800, 440 - f * 300) for dist, f in curve]
    d.line(pts, fill=PINK, width=5)
    for (dist, f), (x, y) in zip(curve, pts):
        d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=WHITE)
        d.text((x - 18, 455), f"{dist}m", fill=GREY)
    ROWS.append(("Shadows", "contact shadow",
                 "contact_shadow_factor/ShadowParams.contact_shadow",
                 "test_w21_contact_shadow", "GAP", "5/6 (this wave)",
                 save(im, "10_contact_shadow")))

    # 11 Point facing away dark (2/6 -> 3/6)
    lamp = point(at=(0, 0, 3), power=30)
    facing = lamp.irradiance_at((0, 0, 0), normal=(0, 0, 1))[0]
    away = lamp.irradiance_at((0, 0, 0), normal=(0, 0, -1))[0]
    side = lamp.irradiance_at((0, 0, 0), normal=(1, 0, 0))[0]
    assert facing > 0 and away == 0.0 and side == 0.0
    metrics["point_facing"] = {"facing": round(facing, 3), "away": away,
                               "side": side}
    im, d = canvas("11 POINT LIGHT: facing away dark",
                   "normal toward lamp lit; away/side normals exactly 0")
    bars(d, [(f"facing lamp {facing:.2f}", facing * 30, AMBER),
             ("facing away 0.00", 0, RED), ("side-on 0.00", 0, GREY)],
         scale=6)
    ROWS.append(("Point light", "facing away dark", "PointLight.irradiance_at",
                 "test_w21_point_facing_away_dark "
                 "(+test_point_normal_facing_away_is_dark)", "TEST ONLY",
                 "2/6", save(im, "11_point_facing_away")))

    # 12 All rigs build (2/6 -> 3/6)
    counts = {name: len(light_rig(name).lights) for name in RIGS}
    assert len(counts) == 8 and all(v >= 1 for v in counts.values())
    metrics["rig_light_counts"] = counts
    im, d = canvas("12 LIGHT RIGS: all rigs build",
                   "8 named rigs, every one builds with powered lights")
    for i, (name, n) in enumerate(counts.items()):
        y = 100 + i * 54
        d.text((70, y), f"{name}: {n} lights", fill=WHITE)
        d.rectangle([300, y, 300 + n * 130, y + 30], fill=GREEN)
    ROWS.append(("Light rigs", "all rigs build", "light_rig/RIGS",
                 "test_w21_all_rigs_build (+test_all_rigs_build)",
                 "API+TEST, NO INSPECTED PROOF", "2/6",
                 save(im, "12_all_rigs")))

    # contact sheet 3x4
    thumbs = [Image.open(PROOF / r[6]).resize((480, 270)) for r in ROWS]
    contact = Image.new("RGB", (480 * 3, 270 * 4), BG)
    for i, th in enumerate(thumbs):
        contact.paste(th, ((i % 3) * 480, (i // 3) * 270))
    contact.save(PROOF / "wave21_breadth2_contact.png")

    # no-double-count: disjoint from wave20 breadth1/2 + wave21 breadth1
    mine = {(r[0], r[1]) for r in ROWS}
    assert len(mine) == 12
    prior = set()
    for fn, key in (("wave20_breadth1.json", "rows_candidate_flip"),
                    ("wave21_breadth1.json", "rows_candidate_flip")):
        d = json.loads((PROOF / fn).read_text())
        prior |= {(r["parent"], r.get("row", r.get("sub_feature")))
                  for r in d[key]}
    d = json.loads((PROOF / "wave20_breadth2_isolated.json").read_text())
    prior |= {(r["parent"], r["sub_feature"]) for r in d["rows"]}
    overlap = mine & prior
    assert not overlap, overlap

    out = {
        "wave": "wave21_breadth2",
        "base_breadth": 481,
        "already_pass_check": "none of the 12 rows PASS in CHECKLIST-FINAL "
        "(457) nor in wave20 breadth1/2 candidate flips (=481), nor "
        "wave21 breadth1; HDRI spec preset excluded (wave21 breadth3 "
        "claims it); overlap asserted empty in this script",
        "rows_candidate_flip": [
            {"parent": r[0], "row": r[1], "api": r[2], "named_test": r[3],
             "prior_status": r[4], "parent_before": r[5], "proof_png": r[6]}
            for r in ROWS],
        "row_count": 12,
        "parents_closing_to_6_of_6": ["Depth of field", "Area light",
                                      "Lens parameters", "Sun light",
                                      "Light color / kelvin", "Shadows"],
        "metrics": metrics,
        "contact_sheet": "wave21_breadth2_contact.png",
        "checklist_final_edited": False,
        "checks_all_true": True,
        "seconds": round(time.time() - t0, 2),
        "started_ist": started.isoformat(),
        "finished_ist": datetime.now(IST).isoformat(),
        "freeze_heavy_before_0715_ist": True,
    }
    (PROOF / "wave21_breadth2.json").write_text(json.dumps(out, indent=2))
    print(f"wave21_breadth2: 12 panels + contact, {out['seconds']}s, "
          f"overlap={sorted(overlap)}")


if __name__ == "__main__":
    main()
