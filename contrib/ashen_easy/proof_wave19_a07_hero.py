"""Wave19 A07 hero 720p: curves + text + bevel + deform + shrinkwrap.

Scene (new): gold "ASHEN" glyphs (text3d bevel) bent along an arc
(curve deform) over a round-bevelled stone plinth, a tapered/twisting
NURBS swoosh tube (curve bevel), a twist+taper bevel-rim column
(simple deform), and a teal sheet shrinkwrapped onto a sphere --
every A07 modifier visible in one frame, rendered with the real
Ashen renderer.  Contact sheet proves the toggles: no-bevel,
no-deform (straight text/column), no-shrinkwrap (flat sheet).

PREDECLARED BUDGET (declared before running, asserted in JSON):
  steady hero frame (2nd render, 1280x720, MSAA 4) <= 30 s
  total wall (build + 5 frames + contact)          <= 300 s
  peak RSS                                         <= 1200 MiB
Freeze: heavy work must finish before 08:00 IST (recorded in JSON).

Run: xvfb-run -a env PYTHONPATH="/tmp/a07deps:contrib:Ashen Core/src" \\
  PYTHONDONTWRITEBYTECODE=1 python contrib/ashen_easy/proof_wave19_a07_hero.py
Preview: same + --width 960 --height 540 --preview (no budget asserts)
"""
import argparse
import json
import math
import resource
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))          # contrib/
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))

import numpy as np
from PIL import Image, ImageDraw

from ashen_core.renderer import Renderer
from ashen_core.scene import Camera, Material, Mesh, Scene, Sun
from ashen_easy.mesh_ops import manifold_report, mesh_volume
from ashen_easy.scene_graph import IndexedMesh, box_mesh, cylinder_mesh, sphere_mesh
from ashen_easy.wave19_a07_modifiers import (
    bevel, curve_bevel_mesh, distance_to_mesh, nurbs_curve, shrinkwrap,
    simple_deform, text_on_curve, to_indexed)
from ashen_easy.text3d import text_object

W, H = 1280, 720
BUDGET_HERO_S = 30.0
BUDGET_WALL_S = 300.0
BUDGET_RSS_MIB = 1200.0
OUT = HERE / "proof"
IST = timezone(timedelta(hours=5, minutes=30))
ARC = [(-3.4, 0.95, 1.60), (-1.7, 0.25, 1.92), (0.0, -0.12, 2.05),
       (1.7, 0.25, 1.92), (3.4, 0.95, 1.60)]


def core_mesh(indexed, smooth=True):
    """IndexedMesh -> core Mesh; smooth = area-weighted vertex normals."""
    verts = [tuple(v) for v in indexed.vertices]
    if smooth:
        acc = [[0.0, 0.0, 0.0] for _ in verts]
        for _fi, tri in indexed.triangulate():
            a, b, c = (verts[i] for i in tri)
            u = tuple(b[k] - a[k] for k in range(3))
            v = tuple(c[k] - a[k] for k in range(3))
            n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                 u[0] * v[1] - u[1] * v[0])
            for i in tri:
                for k in range(3):
                    acc[i][k] += n[k]
        normals = []
        for n in acc:
            ln = math.sqrt(sum(x * x for x in n)) or 1.0
            normals.append(tuple(x / ln for x in n))
        pos, nor = [], []
        for _fi, tri in indexed.triangulate():
            a, b, c = (verts[i] for i in tri)
            u = tuple(b[k] - a[k] for k in range(3))
            v = tuple(c[k] - a[k] for k in range(3))
            if sum((u[1]*v[2]-u[2]*v[1])**2 + (u[2]*v[0]-u[0]*v[2])**2
                   + (u[0]*v[1]-u[1]*v[0])**2 for _ in (0,)) < 1e-18:
                continue                    # degenerate (sphere poles)
            for i in tri:
                pos.append(verts[i])
                nor.append(normals[i])
    else:
        expanded = indexed.expanded()
        pos, nor = expanded["positions"], expanded["normals"]
    return Mesh(np.asarray(pos, dtype="f4"), np.asarray(nor, dtype="f4"))


def moved(mesh, dx=0.0, dy=0.0, dz=0.0):
    return IndexedMesh(mesh.name,
                       [(x + dx, y + dy, z + dz) for x, y, z in mesh.vertices],
                       list(mesh.faces),
                       face_materials=list(mesh.face_materials),
                       material_slots=[s.copy() for s in mesh.material_slots])


def column(sides=36, rings=28, radius=0.42, height=2.9):
    verts, faces = [], []
    for r in range(rings + 1):
        for s in range(sides):
            a = math.tau * s / sides
            # fluted profile so the twist reads
            rr = radius * (1 + 0.10 * math.cos(6 * a))
            verts.append((rr * math.cos(a), rr * math.sin(a),
                          height * r / rings))
    for r in range(rings):
        for s in range(sides):
            s2 = (s + 1) % sides
            faces.append((r * sides + s, r * sides + s2,
                          (r + 1) * sides + s2, (r + 1) * sides + s))
    faces.append(tuple(reversed(range(sides))))
    faces.append(tuple(range(rings * sides, (rings + 1) * sides)))
    return IndexedMesh("column", verts, faces)


def grid(n=30, size=3.1, centre=(3.05, 0.25), z=2.05):
    verts = [(centre[0] - size / 2 + size * i / n,
              centre[1] - size / 2 + size * j / n, z)
             for j in range(n + 1) for i in range(n + 1)]
    faces = [(j * (n + 1) + i, j * (n + 1) + i + 1,
              (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)
             for j in range(n) for i in range(n)]
    return IndexedMesh("drape", verts, faces)


def build_parts():
    """All A07 parts once; variants swap pieces in/out."""
    plinth_raw = box_mesh("Plinth", size=(5.9, 2.3, 0.48))
    plinth = bevel(plinth_raw, width=0.10, segments=4)
    text = text_on_curve("ASHEN", ARC, size=1.30, depth=0.34,
                         bevel=0.038, bevel_segments=3)
    text_flat = moved(to_indexed(text_object(
        "ASHEN", size=1.30, depth=0.34, bevel=0.038,
        bevel_segments=3).mesh), dz=1.42)
    swoosh_curve = nurbs_curve(
        [(-3.6, -1.15, 0.62), (-1.8, -1.55, 0.30), (0.2, -1.7, 0.78),
         (2.0, -1.5, 0.34), (3.7, -1.05, 0.95)],
        weights=(1, 1.4, 1, 1.4, 1), degree=3)
    swoosh = curve_bevel_mesh(swoosh_curve, radius=0.13, sides=16,
                              segments=96, taper=(0.35, 1.0),
                              twist_deg=160)
    col_raw = column()
    col_bevelled = bevel(col_raw, width=0.045, segments=3, angle_deg=45)
    col = simple_deform(simple_deform(col_bevelled, "twist",
                                      angle_deg=165),
                        "taper", factor=-0.38)
    col = moved(col, dx=-3.35, dy=0.35, dz=0.02)
    col_straight = moved(col_bevelled, dx=-3.35, dy=0.35, dz=0.02)
    ball = moved(sphere_mesh("Ball", radius=0.92, segments=40, rings=28),
                 dx=3.05, dy=0.25, dz=0.02)
    sheet = grid(n=48, size=3.0, z=2.25)
    # project-shrinkwrap onto ball+ground (cloth drape), then a
    # nearest-surface pass to conform it to the offset surface
    ground_t = moved(cylinder_mesh("GroundT", radius=7.5, height=0.12,
                                   sides=48), dz=-0.12)
    target = IndexedMesh(
        "drape-target", list(ball.vertices) + list(ground_t.vertices),
        list(ball.faces) + [tuple(i + len(ball.vertices) for i in f)
                            for f in ground_t.faces])
    drape = shrinkwrap(sheet, target, mode="project",
                       direction=(0, 0, -1), offset=0.035)
    drape = shrinkwrap(drape, target, offset=0.035, factor=1.0)
    cubes = [moved(bevel(box_mesh(f"Cube{i}", size=(0.42, 0.42, 0.42)),
                         width=0.07, segments=3),
                   dx=x, dy=-0.52, dz=0.48)
             for i, x in enumerate((-2.35, 2.35))]
    ground = cylinder_mesh("Ground", radius=6.2, height=0.12, sides=64)
    ground = moved(ground, dz=-0.12)
    return locals()


def build_scene(parts, variant="hero"):
    scene = Scene(sun=Sun(direction=(-0.48, -0.38, 0.85), power=2.7,
                          color=(1.0, 0.87, 0.70)),
                  ambient=0.40, fog=0.004,
                  horizon=(0.62, 0.66, 0.70), zenith=(0.05, 0.16, 0.32))
    gold = Material("#e8a83c", roughness=0.28, metallic=0.95)
    copper = Material("#c46a3a", roughness=0.32, metallic=0.95)
    stone = Material("#cfc8ba", roughness=0.62, grain=0.25)
    violet = Material("#6a4fd0", roughness=0.38, metallic=0.15)
    try:
        teal = Material("#159a8c", roughness=0.55, double_sided=True)
    except TypeError:
        teal = Material("#159a8c", roughness=0.55)
    dark = Material("#2b3442", roughness=0.85)
    ball_mat = Material("#3d4a63", roughness=0.35, metallic=0.4)

    scene.add(core_mesh(parts["ground"]), dark)
    plinth = parts["plinth_raw"] if variant == "no_bevel" else parts["plinth"]
    scene.add(core_mesh(plinth, smooth=variant != "no_bevel"), stone)
    text = parts["text_flat"] if variant == "no_deform" else parts["text"]
    scene.add(core_mesh(text, smooth=False), gold)
    scene.add(core_mesh(parts["swoosh"]), copper)
    col = parts["col_straight"] if variant == "no_deform" else parts["col"]
    scene.add(core_mesh(col), violet)
    # rendered ball a touch smaller than the shrinkwrap target so
    # drape face chords at the silhouette cannot poke through
    ball_render = moved(sphere_mesh("BallR", radius=0.865, segments=40,
                                    rings=28), dx=3.05, dy=0.25, dz=0.075)
    scene.add(core_mesh(ball_render), ball_mat)
    sheet = parts["sheet"] if variant == "no_shrinkwrap" else parts["drape"]
    scene.add(core_mesh(sheet), teal)
    for cube in parts["cubes"]:
        scene.add(core_mesh(cube), gold)
    camera = Camera.look_at((0.0, -8.3, 2.75), (0.0, 0.1, 1.30), fov=44)
    return scene, camera


def stats(parts):
    drape_d = [d["distance"] for d in
               distance_to_mesh(parts["drape"].vertices, parts["target"])]
    return {
        "plinth_bevel": {"verts": len(parts["plinth"].vertices),
                         "faces": len(parts["plinth"].faces),
                         "volume": round(mesh_volume(parts["plinth"]), 4),
                         "closed": manifold_report(parts["plinth"])["closed"]},
        "text_on_curve": {"faces": len(parts["text"].faces),
                          "bounds": [[round(c, 3) for c in b]
                                     for b in parts["text"].bounds()]},
        "swoosh_nurbs_tube": {"verts": len(parts["swoosh"].vertices),
                              "faces": len(parts["swoosh"].faces),
                              "volume": round(mesh_volume(parts["swoosh"]), 4),
                              "closed": manifold_report(parts["swoosh"])["closed"],
                              "curve_length": round(parts["swoosh_curve"].length(), 3)},
        "column_twist_taper_bevel": {
            "verts": len(parts["col"].vertices),
            "faces": len(parts["col"].faces),
            "closed": manifold_report(parts["col"])["closed"],
            "bounds": [[round(c, 3) for c in b]
                       for b in parts["col"].bounds()]},
        "shrinkwrap_drape": {"verts": len(parts["drape"].vertices),
                             "distance_min": round(min(drape_d), 4),
                             "distance_max": round(max(drape_d), 4),
                             "offset": 0.035},
    }


def diff_frac(a, b):
    return round(float((np.abs(a.astype(int) - b.astype(int)).max(axis=2)
                        > 8).mean()), 4)


def contact(frames, path):
    order = ["hero", "no_bevel", "no_deform", "no_shrinkwrap"]
    tw, th = 620, 349
    sheet = Image.new("RGB", (tw * 2 + 12, (th + 30) * 2 + 8), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    for i, name in enumerate(order):
        x = 4 + (i % 2) * (tw + 4)
        y = 4 + (i // 2) * (th + 30)
        sheet.paste(Image.fromarray(frames[name]).resize((tw, th)), (x, y + 26))
        draw.text((x + 6, y + 6), f"wave19_a07 {name}", fill=(240, 240, 240))
    sheet.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=W)
    ap.add_argument("--height", type=int, default=H)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    parts = build_parts()
    part_stats = stats(parts)
    frames, times = {}, {}
    with Renderer(args.width, args.height, shadow_size=1536,
                  samples=4) as renderer:
        for name in ("hero", "hero", "no_bevel", "no_deform",
                     "no_shrinkwrap"):
            scene, camera = build_scene(parts, name)
            t = time.time()
            frames[name] = renderer.render(scene, camera)
            times.setdefault(name, []).append(round(time.time() - t, 3))
    hero = frames["hero"]
    suffix = "_preview" if args.preview else "_720p"
    hero_path = OUT / f"wave19_a07_hero{suffix}.png"
    contact_path = OUT / f"wave19_a07_contact{suffix}.png"
    Image.fromarray(hero).save(hero_path)
    contact(frames, contact_path)
    wall = time.time() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    report = {
        "wave": "wave19_a07", "size": [args.width, args.height],
        "renderer": "ashen_core Renderer (moderngl, MSAA4, shadows 1536)",
        "parts": part_stats,
        "frame_seconds": times,
        "hero_steady_s": times["hero"][-1],
        "wall_s": round(wall, 2), "peak_rss_mib": round(rss, 1),
        "budgets": {"hero_s": BUDGET_HERO_S, "wall_s": BUDGET_WALL_S,
                    "rss_mib": BUDGET_RSS_MIB},
        "unique_colours": int(len(np.unique(
            hero.reshape(-1, 3), axis=0))),
        "mean_rgb": [round(float(c), 1) for c in hero.reshape(-1, 3).mean(0)],
        "diff_vs_hero": {k: diff_frac(frames[k], hero)
                         for k in ("no_bevel", "no_deform", "no_shrinkwrap")},
        "finished_ist": datetime.now(IST).isoformat(timespec="seconds"),
        "freeze_08_ist_ok": datetime.now(IST).hour < 8,
        "artifacts": [f"proof/{hero_path.name}", f"proof/{contact_path.name}"],
    }
    if not args.preview:
        assert report["hero_steady_s"] <= BUDGET_HERO_S, report
        assert wall <= BUDGET_WALL_S, report
        assert rss <= BUDGET_RSS_MIB, report
        assert all(v > 0.001 for v in report["diff_vs_hero"].values()), report
        assert part_stats["plinth_bevel"]["closed"]
        assert part_stats["swoosh_nurbs_tube"]["closed"]
        assert part_stats["shrinkwrap_drape"]["distance_max"] < 0.045
        assert part_stats["shrinkwrap_drape"]["distance_min"] > 0.005
    (OUT / f"wave19_a07_proof{suffix}.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
