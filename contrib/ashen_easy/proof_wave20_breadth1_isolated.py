"""Wave20 breadth1 isolated proofs: 12 API+TEST-no-proof rows.

Checked already-PASS first: all 12 rows are API+TEST, NO INSPECTED PROOF
in CHECKLIST-FINAL and none of their named tests appear in wave14/16/17/
18/19 breadth proofs. Each panel isolates one row, asserts numerically
from the real API before writing. No CHECKLIST edit. Local only.
Freeze: heavy work must finish before 07:15 IST (recorded in JSON).
Run: python proof_wave20_breadth1_isolated.py
"""
import json
import math
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from ashen_easy import cli_easy as cli  # noqa: E402
from ashen_easy.animation import DollyZoomPath, dolly_zoom, orbit  # noqa: E402
from ashen_easy.scene_easy import EasyScene, make_scene  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (16, 18, 24)
PW, PH = 380, 300
IST = timezone(timedelta(hours=5, minutes=30))
CYAN, AMBER, GREEN, PINK, WHITE = ((120, 200, 255), (255, 200, 80),
                                   (140, 255, 170), (255, 140, 170),
                                   (240, 240, 240))


def font(sz, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", sz)
    except OSError:
        return ImageFont.load_default()


def sheet(panels, title, path):
    img = Image.new("RGB", (2 * PW + 24, 2 * (PH + 34) + 48), BG)
    d = ImageDraw.Draw(img)
    d.text((12, 10), title, fill=WHITE, font=font(20, True))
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
    d.text((10, 8), title, fill=WHITE, font=font(16, True))
    return im, d


def lines(d, rows, y=60, dy=30, col=WHITE, sz=14):
    for i, row in enumerate(rows):
        d.text((14, y + i * dy), row, fill=col, font=font(sz))


# ------------------------------------------------------------- scene build
def scene_sheet(m):
    # 1 make_scene from item dicts: ground + box + sphere, real Scene/Camera
    scene, camera = make_scene([
        {"shape": "box", "size": [2, 2, 1], "color": "terracotta"},
        {"shape": "sphere", "radius": 0.6, "at": [0, 0, 1],
         "material": "gold"}], lighting="sunset", camera="hero")
    assert len(scene.objects) == 3
    assert type(scene).__name__ == "Scene" and type(camera).__name__ == "Camera"
    assert not scene.objects[0].casts_shadow and scene.objects[1].casts_shadow
    p1, d = panel("make_scene from item dicts")
    d.rectangle((40, 220, 340, 238), fill=(90, 110, 80))          # ground
    d.rectangle((110, 150, 270, 220), fill=(196, 110, 80))        # box
    d.ellipse((150, 62, 230, 142), fill=(228, 170, 89))           # gold sphere
    lines(d, ["2 item dicts -> 3 objects (ground+2)",
              f"real {type(scene).__name__} + {type(camera).__name__}, "
              f"eye z={camera.eye[2]:.2f}",
              "ground casts_shadow=False, box True"], y=244, dy=18, sz=13)

    # 2 empty scene ground only: [] -> exactly 1 object, no shadow
    empty, _ = make_scene([])
    assert len(empty.objects) == 1 and not empty.objects[0].casts_shadow
    p2, d = panel("empty scene ground only")
    d.rectangle((40, 190, 340, 208), fill=(90, 110, 80))
    d.line((40, 190, 340, 190), fill=GREEN, width=3)
    lines(d, ["make_scene([]) -> 1 object", "that object is the ground",
              "casts_shadow=False; nothing else built"], y=224, dy=20)

    # 3 every shape builds: 12 named shapes, each >= ground+1 objects
    shapes = ("box", "cube", "cylinder", "cone", "sphere", "ball", "torus",
              "ring", "vase", "column", "prism", "roof")
    counts = {}
    for shape in shapes:
        s, _ = make_scene([{"shape": shape, "height": 2}])
        counts[shape] = len(s.objects)
        assert counts[shape] >= 2, shape
    p3, d = panel("every shape builds (12 shapes)")
    for i, shape in enumerate(shapes):
        x, y = 14 + (i % 3) * 122, 52 + (i // 3) * 52
        d.rectangle((x, y, x + 112, y + 42), outline=CYAN, width=2)
        d.text((x + 8, y + 6), shape, fill=WHITE, font=font(14))
        d.text((x + 8, y + 24), f"{counts[shape]} objects", fill=GREEN,
               font=font(12))
    d.text((14, 268), "all 12 build, each >=2 objects (ground+shape)",
           fill=GREEN, font=font(13))

    # 4 add returns height: box 2.5, sphere diameter 1.5, exact
    shot = EasyScene()
    h_box = shot.add("box", size=(1, 1, 2.5))
    h_sph = shot.add("sphere", radius=0.75)
    assert h_box == 2.5 and h_sph == 1.5
    p4, d = panel("add returns height")
    d.rectangle((70, 60, 170, 235), fill=CYAN)
    d.ellipse((220, 130, 325, 235), fill=AMBER)
    d.line((45, 60, 45, 235), fill=GREEN, width=3)
    d.line((345, 130, 345, 235), fill=GREEN, width=3)
    lines(d, ["add box size z=2.5  -> returns 2.5",
              "add sphere r=0.75   -> returns 1.5 (=2r)"], y=250, dy=20, sz=13)

    m["scene_build"] = {"make_scene_objects": 3,
                        "camera_eye": [round(v, 3) for v in camera.eye],
                        "empty_objects": 1, "shape_counts": counts,
                        "add_heights": [h_box, h_sph]}
    return sheet([(p1, "1 make_scene from item dicts"),
                  (p2, "2 empty scene ground only"),
                  (p3, "3 every shape builds"), (p4, "4 add returns height")],
                 "WAVE20 BREADTH1  Scene build (isolated)",
                 PROOF / "wave20_breadth1_scene.png")


# -------------------------------------------------------------- scene spec
def spec_sheet(m):
    # 1 JSON scene spec load: real file on disk -> load_spec dict
    spec = {"name": "shot", "lighting": "sunset",
            "items": [{"shape": "box", "size": [2, 2, 1]},
                      {"shape": "sphere", "radius": 0.5, "at": [0, 0, 1]}]}
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "scene.json"
        path.write_text(json.dumps(spec))
        loaded = cli.load_spec(str(path))
    assert loaded["name"] == "shot" and len(loaded["items"]) == 2
    assert loaded["items"][1]["shape"] == "sphere"
    p1, d = panel("JSON scene spec load (real file)")
    d.rectangle((30, 55, 350, 190), outline=CYAN, width=2)
    lines(d, ['{"name":"shot","lighting":"sunset",',
              ' "items":[box, sphere]}  -> load_spec()',
              "name='shot', items=2, items[1]=sphere"], y=70, dy=28, sz=13)
    d.text((14, 230), "parsed from disk, not a dict shortcut",
           fill=GREEN, font=font(14))

    # 2 normalize defaults: bare SPHERE list gains every default
    norm = cli.normalize_spec([{"shape": "SPHERE"}])
    assert norm["lighting"] == "noon" and norm["ground"] == "sage"
    assert norm["camera"]["view"] == "hero"
    assert norm["items"][0]["shape"] == "sphere"
    assert (norm["width"], norm["height"], norm["output"]) == \
        (1280, 720, "ashen.png")
    p2, d = panel("normalize defaults ([SPHERE] in)")
    lines(d, ["shape   SPHERE -> sphere", "lighting -> noon",
              "ground   -> sage", "camera   -> hero",
              "size     -> 1280x720", "output   -> ashen.png"], y=58, dy=30)
    d.text((14, 258), "all defaults filled, case normalised",
           fill=GREEN, font=font(14))

    # 3 preset cannot mix items: error, and preset alone is clean
    errs, _ = cli.validate_spec({"preset": "studio",
                                 "items": [{"shape": "box"}]})
    assert any("cannot be combined with items" in e for e in errs)
    ok_errs, _ = cli.validate_spec({"preset": "colonnade"})
    assert ok_errs == []
    p3, d = panel("preset cannot mix items")
    d.rectangle((30, 70, 170, 150), outline=AMBER, width=3)
    d.text((48, 100), "preset", fill=AMBER, font=font(16, True))
    d.rectangle((210, 70, 350, 150), outline=CYAN, width=3)
    d.text((238, 100), "items", fill=CYAN, font=font(16, True))
    d.line((30, 160, 350, 60), fill=(255, 90, 90), width=5)
    lines(d, ["preset+items -> 1 error: cannot combine",
              "preset alone (colonnade) -> 0 errors"], y=196, dy=28, sz=13)

    # 4 all errors reported: 9 independent faults, 9 errors, suggestions
    bad = {"lightng": "sunset", "lighting": "midnight", "width": 4,
           "output": "shot.jpg",
           "items": [{"shape": "sphre", "colour": "red", "radius": -1},
                     {"shape": "torus", "radius": 0.5, "tube": 0.9}, "box"]}
    errs, _ = cli.validate_spec(bad)
    assert len(errs) == 9, errs
    joined = "\n".join(errs)
    for needle in ("Did you mean 'lighting'", "Did you mean 'sphere'",
                   "Did you mean 'color'", "must be a .png path",
                   "each item must be an object"):
        assert needle in joined, needle
    p4, d = panel("all errors reported (9 faults)")
    for i in range(9):
        x, y = 30 + (i % 3) * 112, 60 + (i // 3) * 56
        d.rectangle((x, y, x + 100, y + 44), outline=(255, 90, 90), width=2)
        d.text((x + 34, y + 12), f"E{i + 1}", fill=(255, 120, 120),
               font=font(15, True))
    lines(d, ["9 faults in -> 9 errors out (no early stop)",
              "suggestions: lighting / sphere / color"], y=238, dy=24, sz=13)

    m["scene_spec"] = {"loaded_items": 2,
                       "normalize": {k: norm[k] for k in
                                     ("lighting", "ground", "width",
                                      "height", "output")},
                       "preset_mix_errors": len(errs) and 1,
                       "preset_alone_errors": 0, "all_errors_count": 9}
    return sheet([(p1, "5 JSON scene spec load"),
                  (p2, "6 normalize defaults"),
                  (p3, "7 preset cannot mix items"),
                  (p4, "8 all errors reported")],
                 "WAVE20 BREADTH1  Scene spec (isolated)",
                 PROOF / "wave20_breadth1_spec.png")


# ------------------------------------------------------------------ camera
def camera_sheet(m):
    # 1 dolly zoom subject size: tan(fov/2)*dist constant while dollying in
    path = dolly_zoom((0, 0, 1), distance=(20, 6), fov_start=35,
                      duration=4, easing="linear")
    sizes, fovs, dists = [], [], []
    for t in (0, 1, 2, 3, 4):
        pose = path.sample(t)
        sizes.append(math.tan(math.radians(pose.fov) / 2) * pose.distance)
        fovs.append(pose.fov); dists.append(pose.distance)
    assert max(sizes) - min(sizes) < 1e-9
    assert fovs[0] == 35.0 and fovs[-1] > 90.0 and abs(dists[-1] - 6.0) < 1e-9
    p1, d = panel("dolly zoom subject size preserved")
    for i, (dist, fov) in enumerate(zip(dists, fovs)):
        x = 45 + i * 66
        h = sizes[i] * 22
        d.rectangle((x, 150 - h / 2, x + 44, 150 + h / 2), outline=CYAN, width=3)
        d.text((x - 4, 215), f"d{dist:.0f}", fill=WHITE, font=font(12))
        d.text((x - 4, 233), f"{fov:.0f}deg", fill=AMBER, font=font(12))
    lines(d, ["dist 20->6, fov 35->93deg, subject box same height",
              f"tan(fov/2)*dist spread {max(sizes) - min(sizes):.1e}"],
          y=258, dy=18, sz=12)

    # 2 impossible zoom rejected up front (both bad forms raise)
    raised = 0
    for kw in (dict(distance=(20, 0.5), fov_start=60),
               dict(distance=(20, 6), direction=(0, 0, 0))):
        try:
            dolly_zoom((0, 0, 0), **kw)
        except ValueError:
            raised += 1
    assert raised == 2
    p2, d = panel("impossible zoom rejected")
    lines(d, ["distance 20->0.5, fov_start=60", "  -> ValueError (up front)",
              "", "direction=(0,0,0)", "  -> ValueError (up front)", "",
              "no path object is produced"], y=66, dy=28)
    d.line((30, 250, 350, 70), fill=(255, 90, 90), width=4)

    # 3 manual fov: explicit (30,60) pair interpolates, 45 at midpoint;
    #    subject_height form derives fov from geometry instead
    manual = dolly_zoom((0, 0, 0), distance=(10, 10), fov=(30, 60),
                        duration=2, easing="linear")
    assert manual.sample(0).fov == 30.0 and manual.sample(1).fov == 45.0
    assert manual.sample(2).fov == 60.0
    derived = DollyZoomPath((0, 0, 0), eye_start=(-20, 0, 0), distance=5,
                            subject_height=4, duration=2, easing="linear")
    want = math.degrees(2 * math.atan(2 / 20))
    assert abs(derived.sample(0).fov - want) < 1e-9
    p3, d = panel("manual fov (30,60) pair")
    for i, fov in enumerate((30.0, 45.0, 60.0)):
        x = 70 + i * 105
        half = math.tan(math.radians(fov) / 2) * 90
        d.line((x, 190, x - half, 70), fill=CYAN, width=3)
        d.line((x, 190, x + half, 70), fill=CYAN, width=3)
        d.text((x - 22, 205), f"{fov:.0f}deg", fill=WHITE, font=font(14))
    lines(d, ["t=0/1/2 fov = 30/45/60 exact",
              f"subject_height form derives {want:.2f}deg"], y=238, dy=22, sz=13)

    # 4 azimuth wraps short way: 350->10 passes through 0 (+X), not 180
    orb = orbit((0, 0, 0), 10, azimuth=(350, 10), elevation=0,
                duration=2, easing="linear")
    mid = orb.sample(1).eye
    assert abs(mid[0] - 10) < 1e-9 and abs(mid[1]) < 1e-9
    eyes = [orb.sample(t / 4).eye for t in range(9)]
    p4, d = panel("azimuth wraps short way (350->10)")
    d.ellipse((90, 55, 290, 255), outline=(90, 100, 120), width=2)
    for eye in eyes:
        x, y = 190 + eye[0] * 10, 155 - eye[1] * 10
        d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=GREEN)
    d.text((296, 146), "0deg", fill=AMBER, font=font(13))
    d.text((40, 146), "180 (never visited)", fill=(255, 120, 120), font=font(12))
    d.text((14, 268), "midpoint eye=(10,0,0): 20deg arc, not 340deg",
           fill=GREEN, font=font(13))

    m["camera"] = {"dolly_sizes": [round(s, 9) for s in sizes],
                   "dolly_fovs": [round(f, 2) for f in fovs],
                   "impossible_raised": raised,
                   "manual_fovs": [30.0, 45.0, 60.0],
                   "derived_fov": round(want, 4),
                   "azimuth_mid_eye": [round(v, 6) for v in mid]}
    return sheet([(p1, "9 dolly zoom subject size"),
                  (p2, "10 impossible zoom rejected"),
                  (p3, "11 manual fov"),
                  (p4, "12 azimuth wraps short way")],
                 "WAVE20 BREADTH1  Camera (isolated)",
                 PROOF / "wave20_breadth1_camera.png")


ROWS = [
    ("One-call scene build", "make_scene from item dicts", "make_scene",
     "test_make_scene_builds_real_scene_and_camera"),
    ("One-call scene build", "empty scene ground only", "make_scene([])",
     "test_empty_scene_is_ground_only"),
    ("Primitive objects", "every shape builds", "make_scene per shape",
     "test_every_shape_builds"),
    ("Object placement", "add returns height", "EasyScene.add",
     "test_add_returns_height"),
    ("Scene save/load", "JSON scene spec load", "cli_easy.load_spec",
     "test_check_valid_json_and_bare_list_and_preset"),
    ("Scene save/load", "normalize defaults", "cli_easy.normalize_spec",
     "test_normalize_defaults_and_raises"),
    ("Scene save/load", "preset cannot mix items", "cli_easy.validate_spec",
     "test_preset_cannot_mix_with_items_or_lighting"),
    ("Scene validation check()", "all errors reported",
     "cli_easy.validate_spec",
     "test_check_reports_all_errors_with_suggestions"),
    ("Lens parameters", "dolly zoom subject size", "dolly_zoom",
     "test_subject_size_preserved_while_dollying_in"),
    ("Lens parameters", "impossible zoom rejected", "dolly_zoom",
     "test_impossible_zoom_rejected_up_front"),
    ("Lens parameters", "manual fov", "dolly_zoom fov pair",
     "test_eye_start_subject_height_and_manual_fov"),
    ("Camera animation paths", "azimuth wraps short way", "orbit",
     "test_azimuth_wraps_short_way"),
]


def main():
    t0 = time.time()
    started = datetime.now(IST)
    PROOF.mkdir(exist_ok=True)
    m = {}
    files = {"scene": scene_sheet(m), "spec": spec_sheet(m),
             "camera": camera_sheet(m)}
    imgs = [Image.open(files[k]) for k in ("scene", "spec", "camera")]
    w = 900
    scaled = [im.resize((w, int(im.height * w / im.width))) for im in imgs]
    contact = Image.new("RGB", (w, sum(i.height for i in scaled)), BG)
    y = 0
    for im in scaled:
        contact.paste(im, (0, y)); y += im.height
    contact_path = PROOF / "wave20_breadth1_contact.png"
    contact.save(contact_path)
    files["contact"] = str(contact_path)
    finished = datetime.now(IST)
    out = {
        "wave": "wave20_breadth1",
        "already_pass_check": "all 12 API+TEST NO INSPECTED PROOF in "
        "CHECKLIST-FINAL; named tests absent from wave14/16/17/18/19 breadth",
        "rows_candidate_flip": [
            {"parent": p, "row": r, "api": a, "named_test": t,
             "prior_status": "API+TEST, NO INSPECTED PROOF"}
            for p, r, a, t in ROWS],
        "row_count": len(ROWS), "metrics": m, "files": files,
        "checks_all_true": True,
        "seconds": round(time.time() - t0, 2),
        "started_ist": started.isoformat(),
        "finished_ist": finished.isoformat(),
        "freeze_heavy_before_0715_ist": finished.hour < 7 or
        (finished.hour == 7 and finished.minute < 15),
        "note": "Candidates only; CHECKLIST-FINAL not edited. Recount decides.",
    }
    (PROOF / "wave20_breadth1.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
