"""Wave18 A06 proof: REAL external CC0 asset, physics scatter, hero 720p.

Asset (NOT procedural, NOT local-generated): Poly Haven "Barrel 03"
1K glTF set by Serhii Khromov, CC0, downloaded 2026-12-28 from
dl.polyhaven.org via the official files API; full record + MD5/SHA-256
in proof/wave18_a06ext_LICENSE.md.  verify_asset() asserts every hash
before rendering, so the hero cannot silently use a stand-in.

Scene: 30 external barrels scattered (scatter_points, seed 18) over a
12x8 m yard with two raised stone plinths, dropped through
physics.World so each rests on ground/plinth, plus 6 dropped onto
settled barrels (stacked).  Rendered textured (diffuse + ARM
rough/metal + normal map, new pbr_raster UV support) at 1280x720.
Ground/plinths/sky are local Ashen (stated plainly).
Ablations 640x360, same camera/env: flat z=0 (no physics, plinth
barrels buried) and untextured (maps dropped).  Both must move pixels
vs a same-size textured-physics render.

PREDECLARED BUDGET (declared here before running, asserted below):
  instances                    <= 40
  rendered triangles           <= 60000
  scatter wall                 <= 5 s
  physics wall                 <= 20 s
  hero 1280x720 render         <= 300 s
  whole script                 <= 900 s
  peak RSS                     <= 1024 MiB
Freeze: heavy work must finish before 08:00 IST (recorded in JSON).

Run: PYTHONPATH=contrib PYTHONDONTWRITEBYTECODE=1 \
  python contrib/ashen_easy/proof_wave18_a06ext.py
"""
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                       # contrib/

from ashen_easy.pbr_raster import Environment, render      # noqa: E402
from ashen_easy.wave18_a06ext import (                     # noqa: E402
    ASSET, build_scene, peak_rss_mib, place_barrels, verify_asset)

OUT = HERE / "proof"
IST = timezone(timedelta(hours=5, minutes=30))
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
BUDGET = {"declared_before_hero_render": True, "max_instances": 40,
          "max_triangles": 60_000, "scatter_s_max": 5.0,
          "physics_s_max": 20.0, "hero_render_s_max": 300.0,
          "script_s_max": 900.0, "peak_rss_mib_max": 1024.0,
          "width": 1280, "height": 720, "freeze_heavy_before": "08:00 IST"}


def frame_stats(arr):
    return {"size": [int(arr.shape[1]), int(arr.shape[0])],
            "unique_colours": int(len(np.unique(arr.reshape(-1, 3), axis=0))),
            "mean_rgb": [round(float(v), 1)
                         for v in arr.reshape(-1, 3).mean(0)],
            "clipped_frac": round(float((arr.max(axis=2) >= 254).mean()), 4),
            "black_frac": round(float((arr.max(axis=2) <= 4).mean()), 4)}


def diff_stats(a, b):
    d = np.abs(a.astype(int) - b.astype(int))
    return {"changed_px_gt12": int((d.max(axis=2) > 12).sum()),
            "changed_frac_gt12": round(float((d.max(axis=2) > 12).mean()), 4),
            "mean_abs_diff": round(float(d.mean()), 2)}


def main():
    started_ist = datetime.now(IST)
    t_wall = time.perf_counter()
    verification = verify_asset()
    result = place_barrels(count=30, seed=18, stack=6)
    stats = result.stats
    print("placement", json.dumps(stats), flush=True)

    env = Environment.procedural_sky(sun_dir=(0.45, 0.75, 0.35), ground=(0.10, 0.095, 0.08))
    images, renders = {}, {}

    def do_render(mode, label, w, h):
        scene, camera, tris = build_scene(result, mode, env=env)
        t0 = time.perf_counter()
        out = render(scene, camera, width=w, height=h, ssr=False,
                     exposure=1.35)
        renders[label] = {"mode": mode, "render_s": round(
            time.perf_counter() - t0, 2), "triangles": tris,
            **frame_stats(out["image"])}
        images[label] = out["image"]
        print(label, renders[label], flush=True)
        return out

    hero_out = do_render("physics", "hero", 1280, 720)
    Image.fromarray(images["hero"]).save(
        OUT / "wave18_a06ext_hero_720p.png")               # checkpoint
    do_render("physics", "base_640", 640, 360)
    do_render("flat", "flat_640", 640, 360)
    do_render("untextured", "untextured_640", 640, 360)
    finished_ist = datetime.now(IST)

    Image.fromarray(images["flat_640"]).save(
        OUT / "wave18_a06ext_flat_640x360.png")
    Image.fromarray(images["untextured_640"]).save(
        OUT / "wave18_a06ext_untextured_640x360.png")
    panels = [("HERO 720p: EXTERNAL CC0 BARRELS, PHYSICS SCATTER",
               images["hero"]),
              ("FLAT z=0 640x360 (no physics, plinth barrels buried)",
               images["flat_640"]),
              ("UNTEXTURED 640x360 (external maps dropped)",
               images["untextured_640"]),
              ("TEXTURED PHYSICS 640x360 (ablation base)",
               images["base_640"])]
    sheet = Image.new("RGB", (1280, 2 * (360 + 30)), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    for i, (label, arr) in enumerate(panels):
        x0, y0 = (i % 2) * 640, (i // 2) * 390
        sheet.paste(Image.fromarray(arr).resize((640, 360)), (x0, y0))
        draw.text((x0 + 8, y0 + 364), label, font=FONT, fill=(235, 240, 250))
    sheet.save(OUT / "wave18_a06ext_contact.png")

    albedo = hero_out["passes"]["albedo"]
    hit = np.isfinite(hero_out["passes"]["depth"])
    d_flat = diff_stats(images["base_640"], images["flat_640"])
    d_untex = diff_stats(images["base_640"], images["untextured_640"])
    wall_s = time.perf_counter() - t_wall
    rss = peak_rss_mib()
    checks = {
        "asset_hashes_match_licence_record": verification["all_ok"],
        "asset_counts_1126v_1473t": verification["vertices"] == 1126
            and verification["triangles"] == 1473,
        "instances_within_budget": stats["instances"] <= 40,
        "triangles_within_budget": stats["triangles"] <= 60_000,
        "scatter_within_budget": stats["scatter_s"] <= 5.0,
        "physics_within_budget": stats["physics_s"] <= 20.0,
        "supports_ground_plinth_stacked":
            stats["supports"].get("ground", 0) >= 10
            and stats["supports"].get("plinth_west", 0) >= 3
            and stats["supports"].get("plinth_east", 0) >= 3
            and stats["supports"].get("stacked", 0) == 6
            and "airborne" not in stats["supports"],
        "penetration_le_0.01m":
            stats["worst_static_penetration"] <= 0.01
            and stats["worst_pair_penetration"] <= 0.01,
        "settled": stats["sleeping"] >= 32 and stats["max_speed"] <= 0.11,
        "flat_buries_plinth_barrels":
            stats["flat_z0_buried_in_plinths"] >= 8,
        "hero_1280x720": images["hero"].shape == (720, 1280, 3),
        "hero_rich_not_black":
            renders["hero"]["unique_colours"] > 8000
            and renders["hero"]["black_frac"] < 0.05,
        "hero_not_blown_out": renders["hero"]["clipped_frac"] < 0.08,
        "textured_far_richer_than_untextured":
            renders["base_640"]["unique_colours"]
            > 2.5 * renders["untextured_640"]["unique_colours"],
        "flat_moves_pixels": d_flat["changed_frac_gt12"] > 0.01,
        "untextured_moves_pixels": d_untex["changed_frac_gt12"] > 0.03,
        "hero_render_within_budget": renders["hero"]["render_s"] <= 300.0,
        "wall_within_budget": wall_s <= 900.0,
        "peak_rss_within_budget": rss <= 1024.0,
        "freeze_heavy_before_0800_ist": finished_ist.hour < 8,
    }
    report = {
        "wave": "wave18 A06 external CC0 asset physics scatter",
        "external_asset": ASSET,
        "verification": verification,
        "scene": "36 instances of the external Barrel 03 mesh+maps "
                 "(30 scattered + 6 stacked) over local ground + 2 "
                 "stone plinths; procedural sky/sun",
        "budget_predeclared": BUDGET,
        "placement": stats, "plinths": result.plinths,
        "instances": result.instances,
        "renders": renders,
        "hero_albedo_std": round(float(albedo[hit].std()), 4),
        "diff_base_vs_flat": d_flat,
        "diff_base_vs_untextured": d_untex,
        "measured": {"wall_s": round(wall_s, 1), "peak_rss_mib": rss,
                     "started_ist": started_ist.isoformat(timespec="seconds"),
                     "finished_ist":
                         finished_ist.isoformat(timespec="seconds")},
        "honest_limits": [
            "external asset is the barrel mesh + 1K maps; ground, "
            "plinths and sky are local Ashen",
            "physics proxy is an AABB footprint x height; yaw-only, "
            "no tipping (physics.World documented limit); 2/36 bodies "
            "keep a <=0.09 m/s solver limit-cycle instead of sleeping",
            "ARM R channel (AO) not applied; diffuse/rough/metal/"
            "normal maps are. 1K maps, CPU raster, no SSR in proof",
            "instance scale 0.95-1.45x varies the real 0.93 m barrel"],
        "files": ["proof/wave18_a06ext_hero_720p.png",
                  "proof/wave18_a06ext_flat_640x360.png",
                  "proof/wave18_a06ext_untextured_640x360.png",
                  "proof/wave18_a06ext_contact.png",
                  "proof/wave18_a06ext_LICENSE.md",
                  "proof/wave18_a06ext_assets/"],
        "checks": checks, "all_checks_pass": all(checks.values()),
    }
    (OUT / "wave18_a06ext_proof.json").write_text(
        json.dumps(report, indent=1) + "\n")
    print(json.dumps({"placement": stats, "renders": renders,
                      "diff_flat": d_flat, "diff_untextured": d_untex,
                      "wall_s": round(wall_s, 1), "peak_rss_mib": rss,
                      "checks": checks,
                      "all_checks_pass": report["all_checks_pass"]},
                     indent=1))
    assert report["all_checks_pass"], checks


if __name__ == "__main__":
    main()
