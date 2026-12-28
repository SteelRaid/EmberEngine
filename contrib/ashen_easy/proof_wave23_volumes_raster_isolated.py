"""Wave23 isolated proofs: Volumes + Raster (Eevee-like), 12 rows.

Each panel isolates one row; metrics and density slices come from
wave23_volumes_raster.run_all(), which asserts numerically against
the real API before any PNG is drawn. Writes proof/wave23_volumes_
raster_*.png (12 + contact) + proof/wave23_volumes_raster.json, and
the report copy goals hidden_files/wave23-volumes-raster.json.
CHECKLIST-FINAL NOT edited. Local only, light (12^3 grids).
Run: python3 proof_wave23_volumes_raster_isolated.py
"""
import json
import sys
import textwrap
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from ashen_easy import wave23_volumes_raster as w23  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
REPORT = (HERE.parents[2] / "goals" /
          "ashen-engine-fork-blender-level-3d-low-ram" /
          "hidden_files" / "wave23-volumes-raster.json")
BG, WHITE, GREY = (16, 18, 24), (240, 240, 240), (150, 155, 165)
CYAN, AMBER, GREEN, PINK = ((80, 200, 255), (255, 200, 80),
                            (110, 230, 140), (255, 110, 160))
W, H = 960, 540
IST = timezone(timedelta(hours=5, minutes=30))
SLUGS = ["01_boundary_clamp", "02_diffusion_conserves",
         "03_dissipation_decay", "04_wind_moves",
         "05_hot_rises_cold_not", "06_campfire_chimney_emitters",
         "07_render_png_path", "08_renderer_missing_explains",
         "09_flag_map_construct", "10_rigs_construct_scene",
         "11_preview_counts_plan", "12_preview_writes_nothing"]


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for root in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/"):
        if Path(root + name).exists():
            return ImageFont.truetype(root + name, size)
    return ImageFont.load_default()


def assert_not_claimed_elsewhere():
    mine = {(p, s) for p, s, *_ in w23.ROWS}
    publish = HERE.parents[2] / "emberengine-publish" / "repo" / "proof"
    checked = []
    for folder in (PROOF, publish):
        if not folder.exists():
            continue
        for path in sorted(folder.glob("wave2*.json")):
            if "volumes_raster" in path.name:
                continue
            checked.append(path.name)
            try:
                data = json.loads(path.read_text())
            except ValueError:
                continue
            rows = data.get("rows") if isinstance(data, dict) else None
            for row in rows if isinstance(rows, list) else []:
                if not isinstance(row, dict):
                    continue
                key = (row.get("parent"),
                       row.get("sub_feature") or row.get("sub")
                       or row.get("row"))
                assert key not in mine, f"{key} already in {path.name}"
    return checked


def canvas(title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 78], fill=(24, 32, 46))
    d.text((28, 14), title, font=font(26, True), fill=WHITE)
    d.text((28, 48), subtitle, font=font(17), fill=GREY)
    return img, d


def lines(d, rows, x=44, y=118, dy=40, size=20):
    for text, colour in rows:
        for part in textwrap.wrap(text, 72) or [""]:
            d.text((x, y), part, font=font(size), fill=colour)
            y += dy
    return y


def tally_dots(d, tally):
    done = int(tally.split("->")[1].strip()[0])
    for i in range(6):
        x = 760 + i * 30
        d.ellipse([x, 96, x + 20, 116],
                  fill=GREEN if i < done else BG, outline=GREY, width=2)
    d.text((760, 122), tally, font=font(16, True), fill=GREEN)


def heatmap(d, grid, x, y, cell=22, label=""):
    peak = max((max(r) for r in grid), default=0) or 1.0
    for j, row in enumerate(grid):
        for i, val in enumerate(row):
            t = min(1.0, val / peak)
            col = (int(20 + 235 * t), int(30 + 140 * t * t),
                   int(60 + 60 * (1 - t)))
            d.rectangle([x + i * cell, y + j * cell,
                         x + (i + 1) * cell - 2, y + (j + 1) * cell - 2],
                        fill=col)
    if label:
        d.text((x, y + len(grid) * cell + 8), label,
               font=font(16), fill=GREY)


def draw(i, row):
    m = row["metrics"]
    img, d = canvas(f"{i + 1:02d} {row['parent'].upper()}: "
                    f"{row['sub_feature']}",
                    f"{row['api']}  |  {row['named_test']}")
    tally_dots(d, row["parent_tally_if_flipped"])
    slug = SLUGS[i]
    if slug == "01_boundary_clamp":
        lines(d, [(f"closed fill {m['fill']}: centre "
                   f"{m['closed_centre']:.2f}, edge {m['closed_edge']:.2f}",
                   WHITE),
                  (f"closed sample at x=50 (far outside): "
                   f"{m['closed_far_outside']:.2f}  <- clamped", GREEN),
                  (f"open sample at x=50: {m['open_far_outside']:.2f}  "
                   f"<- empty outside", AMBER)])
        heatmap(d, m["slice"], 600, 170, label="closed slice z=2")
    elif slug == "02_diffusion_conserves":
        lines(d, [(f"24 steps, closed box, no dissipation", WHITE),
                  (f"total density {m['total_before']} -> "
                   f"{m['total_after']}  (conserved)", GREEN),
                  (f"max density {m['max_before']} -> {m['max_after']}  "
                   f"(spread out)", CYAN),
                  (f"sample at x=1 after: {m['sample_x1_after']} > 0",
                   WHITE)])
        heatmap(d, m["slice_before"], 560, 170, cell=13, label="before")
        heatmap(d, m["slice"], 740, 170, cell=13, label="after 1s")
    elif slug == "03_dissipation_decay":
        lines(d, [(f"peak density {m['peak_density']} -> "
                   f"{m['density_after_1s']} after 1s", GREEN),
                  (f"peak temp {m['peak_temperature_K']}K -> "
                   f"{m['temperature_after_1s_K']}K after 1s", AMBER),
                  (f"ambient {m['ambient_K']}K (still above it)", WHITE)])
        heatmap(d, m["slice"], 620, 170, label="slice z=2 after 1s")
    elif slug == "04_wind_moves":
        lines(d, [(f"wind {m['wind']}, 24 steps", WHITE),
                  (f"centroid x {m['centroid_x_before']} -> "
                   f"{m['centroid_x_after']}", GREEN),
                  (f"moved +{m['moved']} downwind", CYAN)])
        heatmap(d, m["slice"], 620, 170, label="slice z=2 after 1s")
    elif slug == "05_hot_rises_cold_not":
        lines(d, [(f"hot puff (1100K) centroid z: "
                   f"{m['hot_centroid_z']}", AMBER),
                  (f"cold puff (293K) centroid z: "
                   f"{m['cold_centroid_z']}", CYAN),
                  (f"rise gap {m['rise_gap']} after 24 steps", GREEN)])
        heatmap(d, m["slice_hot"], 560, 190, cell=13, label="hot z=2")
        heatmap(d, m["slice_cold"], 740, 190, cell=13, label="cold z=1")
    elif slug == "06_campfire_chimney_emitters":
        rows = [("campfire emitters: 2", WHITE)]
        for e in m["campfire_emitters"]:
            rows.append((f"  at {e['position']} rate {e['rate']} "
                         f"temp {e['temperature_K']}K", AMBER))
        rows.append((f"chimney emitters: {m['chimney_emitters']}, "
                     f"centroid x after 2s "
                     f"{m['chimney_centroid_after_2s'][0]}", GREEN))
        rows.append(("chimney smoke bent downwind (x > 0.3)", CYAN))
        lines(d, rows)
        heatmap(d, m["slice"], 660, 230, cell=11, label="chimney z=1")
    elif slug == "07_render_png_path":
        lines(d, [("render_png(scene, 'shot.jpg') rejected:", WHITE),
                  (m["jpg_rejected"], PINK),
                  ("render_png('nope', 'shot.png') rejected:", WHITE),
                  (m["bad_input_rejected"], PINK)], dy=36, size=19)
    elif slug == "08_renderer_missing_explains":
        lines(d, [(f"moderngl present: {m['moderngl_present']}", AMBER),
                  (f"make_scene([]) built: {m['scene_type']} + "
                   f"{m['camera_type']}", GREEN),
                  ("render_png error explains the fix:", WHITE),
                  (m["error"] or "(renderer present; no error)", PINK)],
              dy=36, size=19)
    elif slug == "09_flag_map_construct":
        lines(d, [(f"{m['spec_count']} specs (flag india 4 + country "
                   f"fills 6 + map roles 5)", WHITE),
                  (f"all {m['constructed']} constructed as real Ashen "
                   f"Core Material", GREEN)])
        x, y = 44, 240
        for name, hexcol in zip(m["names"], m["colors"]):
            rgb = tuple(int(hexcol[k:k + 2], 16) for k in (1, 3, 5))
            d.rounded_rectangle([x, y, x + 52, y + 52], 8, fill=rgb,
                                outline=GREY, width=2)
            d.text((x, y + 58), name[:10], font=font(13), fill=GREY)
            x += 88
            if x > W - 110:
                x, y = 44, y + 110
    elif slug == "10_rigs_construct_scene":
        lines(d, [(f"all {m['rig_count']} light rigs built as real "
                   f"Scene+Sun, fields match", GREEN)], y=110)
        y = 170
        for r in m["rigs"]:
            hz = tuple(int(c * 255) for c in r["horizon"])
            zn = tuple(int(c * 255) for c in r["zenith"])
            d.text((44, y), f"{r['name']:<9} ambient {r['ambient']:.2f} "
                            f"fog {r['fog']:.3f} sun {r['sun_power']:.1f}",
                   font=font(19), fill=WHITE)
            for k in range(24):
                t = k / 23
                col = tuple(int(zn[c] + (hz[c] - zn[c]) * t)
                            for c in range(3))
                d.rectangle([560 + k * 14, y, 560 + (k + 1) * 14 - 1,
                             y + 24], fill=col)
            y += 44
    elif slug == "11_preview_counts_plan":
        lines(d, [(f"items {m['items']}  by_shape {m['by_shape']}", WHITE),
                  (f"scene_objects {m['scene_objects']} (ground+box+"
                   f"sphere+column x3)", GREEN),
                  (f"bounds min {m['bounds']['min']}  "
                   f"max {m['bounds']['max']}", CYAN),
                  (f"render plan: {m['render']['output']} "
                   f"{m['render']['width']}x{m['render']['height']}",
                   AMBER),
                  (f"lighting {m['lighting']}", WHITE)])
    elif slug == "12_preview_writes_nothing":
        rows = [(f"files before: {m['files_before']}", WHITE)]
        for run in m["runs"]:
            rows.append((f"{' '.join(run['argv'])} -> exit "
                         f"{run['code']}", CYAN))
        rows += [(f"files after: {m['files_after']}", GREEN),
                 (f"out.png written: {m['out_png_written']}", AMBER)]
        lines(d, rows)
    d.text((28, H - 34), "wave23 volumes+raster | real API metrics, "
                         "asserted before drawing",
           font=font(15), fill=GREY)
    return img


def main():
    start = time.time()
    checked = assert_not_claimed_elsewhere()
    report = w23.run_all()
    assert report["checks_all_true"]
    PROOF.mkdir(exist_ok=True)
    panels = []
    for i, row in enumerate(report["rows"]):
        img = draw(i, row)
        name = f"wave23_volumes_raster_{SLUGS[i]}.png"
        img.save(PROOF / name)
        row["proof_png"] = name
        panels.append(img)
    contact = Image.new("RGB", (W // 2 * 3, H // 2 * 4), BG)
    for i, img in enumerate(panels):
        contact.paste(img.resize((W // 2, H // 2)),
                      ((i % 3) * W // 2, (i // 3) * H // 2))
    contact.save(PROOF / "wave23_volumes_raster_contact.png")
    out = {
        "wave": "wave23_volumes_raster",
        "area": "13 Volumes + 14 Raster Rendering (Eevee-like)",
        "baseline_breadth": 608,
        "baseline_note": "wave22 checkpoint 608/1038; other wave23 "
                         "slots excluded, not counted here",
        "candidate_flip_to": 620,
        "excluded": f"wave20/21/22 breadth JSONs + other wave23 "
                    f"proof JSONs on disk; {len(checked)} files checked",
        "parents_advancing": [
            "Voxel volume core 2/6 -> 3/6",
            "Volume step solver 0/6 -> 4/6",
            "Volume presets 1/6 -> 2/6",
            "Raster render PNG 0/6 -> 2/6",
            "Raster materials shading 3/6 -> 5/6",
            "Preview render 0/6 -> 2/6"],
        "parents_closing_to_6_of_6": [],
        "rows": report["rows"],
        "row_count": report["row_count"],
        "checks_all_true": True,
        "contact_png": "wave23_volumes_raster_contact.png",
        "checklist_final_edited": False,
        "generated_ist": datetime.now(IST).isoformat(timespec="seconds"),
        "seconds": round(time.time() - start, 2),
        "note": "Light proof: 12^3 grids, no renderer/GPU. "
                "render_png rows prove path/input validation and the "
                "missing-renderer explanation (moderngl absent here), "
                "not a rendered PNG.",
    }
    text = json.dumps(out, indent=1)
    (PROOF / "wave23_volumes_raster.json").write_text(text)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text)
    print(f"OK 12 panels + contact, {out['seconds']}s, "
          f"checked {len(checked)} prior JSONs")
    print(REPORT)


if __name__ == "__main__":
    main()
