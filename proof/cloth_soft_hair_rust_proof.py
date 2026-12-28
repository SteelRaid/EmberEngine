"""Proof: cloth + soft body + hair, all stepped by the Rust core (v3).

Run from repo root:
  python3 contrib/ashen_easy/proof/cloth_soft_hair_rust_proof.py

16 panels at 480x270 stitched to cloth_soft_hair_rust.png (1920x1080)
+ cloth_soft_hair_rust.json with measured numbers.  Panels are
software-shaded (PIL painter's algorithm, no GL -- moderngl is not
installed in this environment) from the real cloth.Cloth /
soft_hair.SoftBody / soft_hair.Hair positions, which this script
asserts are stepped by the Rust kernels (ashen_cloth_step /
ashen_soft_step / ashen_hair_step), not the Python fallback.
Bit-identical parity vs the Python solver is in
tests/test_rust_soft_hair.py; speed is in benchmark_rust.py.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                  # contrib/ashen_easy/
import rust_accel
from cloth import drape, flag
from soft_hair import hair_cap, jelly_cube

status = rust_accel.status()
assert status["available"] and status["version"] >= 3, status

PANEL_W, PANEL_H = 480, 270
out = {"rust": status}
panels = []          # (label, target, distance, drawables)
COLORS = {"red": (198, 52, 44), "teal": (32, 140, 140),
          "gold": (214, 164, 52), "brown": (96, 62, 36),
          "sand": (216, 196, 160), "stone": (140, 140, 146),
          "charcoal": (52, 54, 60), "sage": (150, 168, 138)}


def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])
def _unit(a):
    n = math.sqrt(sum(v * v for v in a)) or 1.0
    return tuple(v / n for v in a)


def sphere_mesh(center, radius, rings=10, sectors=16):
    pos = [(center[0], center[1], center[2] + radius)]
    for r in range(1, rings):
        phi = math.pi * r / rings
        for k in range(sectors):
            th = 2 * math.pi * k / sectors
            pos.append((center[0] + radius * math.sin(phi) * math.cos(th),
                        center[1] + radius * math.sin(phi) * math.sin(th),
                        center[2] + radius * math.cos(phi)))
    bottom = len(pos)
    pos.append((center[0], center[1], center[2] - radius))
    faces = []
    idx = lambda r, k: 1 + (r - 1) * sectors + (k % sectors)
    for k in range(sectors):
        faces.append((0, idx(1, k + 1), idx(1, k)))
        faces.append((bottom, idx(rings - 1, k), idx(rings - 1, k + 1)))
    for r in range(1, rings - 1):
        for k in range(sectors):
            faces.append((idx(r, k), idx(r, k + 1), idx(r + 1, k + 1)))
            faces.append((idx(r, k), idx(r + 1, k + 1), idx(r + 1, k)))
    return pos, faces


def draw_panel(label, target, distance, drawables):
    """Snapshot one panel: drawables are ('mesh', pos, faces, color,
    double_sided) / ('lines', polylines, color, width)."""
    panels.append((label, target, distance, drawables))


def render_panel(target, distance, drawables):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (PANEL_W, PANEL_H), (176, 198, 220))
    draw = ImageDraw.Draw(img)
    eye = (target[0] + distance * 0.52, target[1] - distance * 0.82,
           target[2] + distance * 0.42)
    fwd = _unit(_sub(target, eye))
    right = _unit(_cross(fwd, (0, 0, 1)))
    up = _cross(right, fwd)
    focal = PANEL_H * 1.15
    light = _unit((-0.45, -0.55, 0.75))

    def project(p):
        d = _sub(p, eye)
        z = sum(d[i] * fwd[i] for i in range(3))
        if z < 0.1:
            return None
        return (PANEL_W / 2 + focal * sum(d[i] * right[i]
                                          for i in range(3)) / z,
                PANEL_H / 2 - focal * sum(d[i] * up[i]
                                          for i in range(3)) / z, z)

    # ground quad + grid
    ground = [(-5, -5, 0), (5, -5, 0), (5, 5, 0), (-5, 5, 0)]
    pts = [project(p) for p in ground]
    if all(pts):
        draw.polygon([(p[0], p[1]) for p in pts], fill=COLORS["sage"])
    for k in range(-5, 6):
        for a, b in (((k, -5, 0), (k, 5, 0)), ((-5, k, 0), (5, k, 0))):
            pa, pb = project(a), project(b)
            if pa and pb:
                draw.line([(pa[0], pa[1]), (pb[0], pb[1])],
                          fill=(128, 148, 118), width=1)

    tris, lines = [], []
    for item in drawables:
        if item[0] == "mesh":
            _, pos, faces, color, double = item
            base = COLORS[color]
            for f in faces:
                tri = [pos[i] for i in f]
                proj = [project(p) for p in tri]
                if any(p is None for p in proj):
                    continue
                n = _unit(_cross(_sub(tri[1], tri[0]), _sub(tri[2], tri[0])))
                shade = sum(n[i] * light[i] for i in range(3))
                if double:
                    shade = abs(shade)
                k = 0.32 + 0.68 * max(0.0, shade)
                tris.append((sum(p[2] for p in proj) / 3,
                             [(p[0], p[1]) for p in proj],
                             tuple(int(c * k) for c in base)))
        else:
            _, polylines, color, width = item
            for line in polylines:
                proj = [project(p) for p in line]
                if any(p is None for p in proj):
                    continue
                lines.append((sum(p[2] for p in proj) / len(proj),
                              [(p[0], p[1]) for p in proj],
                              COLORS[color], width))
    for _, pts, fill in sorted(tris, key=lambda t: -t[0]):
        draw.polygon(pts, fill=fill)
    for _, pts, fill, width in sorted(lines, key=lambda t: -t[0]):
        draw.line(pts, fill=fill, width=width, joint="curve")
    return img


def advance(sim, t_now, target, substeps):
    while t_now < target - 1e-9:
        sim.step(1 / 24, substeps=substeps)
        t_now += 1 / 24
    return t_now


# ---------------------------------------------------------- row 1: flag
flag_cloth = flag(cols=21, rows=13)
flag_start = list(flag_cloth.positions)
t_now = 0.0
for target in (0.0, 0.5, 1.0, 1.75):
    t_now = advance(flag_cloth, t_now, target, substeps=15)
    mesh = flag_cloth.mesh_data()
    draw_panel(f"rust cloth flag t={target:.2f}s", (0, 0.2, 1.7), 8.5,
               [("lines", [[(-1.2, 0, 0), (-1.2, 0, 3.4)]],
                 "charcoal", 4),
                ("mesh", mesh.vertices, mesh.faces, "red", True)])
mean_strain, max_strain = flag_cloth.strain()
out["flag"] = {
    "particles": flag_cloth.particle_count,
    "constraints": flag_cloth.stats()["constraints"],
    "pinned_edge_moved_m": max(
        math.dist(flag_start[i], flag_cloth.positions[i])
        for i in flag_cloth.pinned),
    "tip_at_1.75s": [round(v, 3) for v in
                     flag_cloth.positions[flag_cloth.index(20, 6)]],
    "mean_strain": round(mean_strain, 4),
    "max_strain": round(max_strain, 4),
}

# --------------------------------------------------------- row 2: drape
drape_cloth = drape(size=2.6, at=(0, 0, 2.0), cols=21, rows=21)
drape_cloth.add_sphere((0, 0, 0.8), radius=0.8)
t_now = 0.0
for target in (0.0, 0.4, 1.0, 2.5):
    t_now = advance(drape_cloth, t_now, target, substeps=15)
    mesh = drape_cloth.mesh_data()
    spos, sfaces = sphere_mesh((0, 0, 0.8), 0.8)
    draw_panel(f"rust cloth drape t={target:.2f}s", (0, 0, 0.9), 7.5,
               [("mesh", spos, sfaces, "stone", False),
                ("mesh", mesh.vertices, mesh.faces, "teal", True)])
mean_strain, max_strain = drape_cloth.strain()
out["drape"] = {
    "particles": drape_cloth.particle_count,
    "closest_particle_to_sphere_centre_m": round(min(
        math.dist(p, (0, 0, 0.8)) for p in drape_cloth.positions), 3),
    "sphere_radius_m": 0.8,
    "centre_particle": [round(v, 3) for v in
                        drape_cloth.positions[drape_cloth.index(10, 10)]],
    "corner_z": round(drape_cloth.positions[drape_cloth.index(0, 0)][2], 3),
    "mean_strain": round(mean_strain, 4),
    "max_strain": round(max_strain, 4),
}

# ---------------------------------------------------- row 3: jelly cube
jelly = jelly_cube(size=1.3, at=(0, 0, 2.3), resolution=5,
                   plastic_yield=0.08, plastic_rate=0.6)
min_h, min_vol = 9.9, 9.9
t_now = 0.0
for target in (0.0, 0.55, 0.85, 1.7):
    while t_now < target - 1e-9:
        jelly.step(1 / 24, substeps=20)
        t_now += 1 / 24
        lo, hi = jelly.bounds()
        min_h = min(min_h, hi[2] - lo[2])
        min_vol = min(min_vol, abs(jelly.volume()) / jelly.rest_volume)
    lo, hi = jelly.bounds()
    mesh = jelly.mesh_data()
    draw_panel(f"rust jelly t={target:.2f}s h={hi[2] - lo[2]:.2f}",
               (0, 0, 1.0), 7.5,
               [("mesh", mesh.vertices, mesh.faces, "gold", False)])
lo, hi = jelly.bounds()
out["jelly"] = {
    "particles": jelly.particle_count,
    "springs": len(jelly.springs),
    "rest_height": 1.3,
    "min_height": round(min_h, 3),
    "min_volume_ratio": round(min_vol, 3),
    "settled_height": round(hi[2] - lo[2], 3),
    "centroid": [round(v, 3) for v in jelly.centroid()],
}

# ------------------------------------------- row 4: hair wind + scalp move
hair = hair_cap(guides=64, length=1.15, wind=(3.5, 1.0, 0), clump=0.5)
tip_start = hair.stats()["mean_tip"]
t_now = 0.0
for target, label in ((0.0, "rust hair t=0.00s"),
                      (0.5, "rust hair wind t=0.50s"),
                      (1.0, "rust hair wind t=1.00s"),
                      (1.5, "rust hair scalp moved t=1.50s")):
    if target == 1.5:
        hair.move_scalp((0.5, 0, 1.75))
    t_now = advance(hair, t_now, target, substeps=12)
    spos, sfaces = sphere_mesh(hair.center, hair.radius)
    draw_panel(label, (0.2, 0, 1.45), 5.2,
               [("mesh", spos, sfaces, "sand", False),
                ("lines", hair.all_strands(children_per_guide=3),
                 "brown", 2)])
tips, mean_tip = hair.tips(), hair.stats()["mean_tip"]
out["hair"] = {
    "guides": hair.guide_count,
    "segments": hair.segments,
    "mean_tip_start": [round(v, 3) for v in tip_start],
    "mean_tip_end": [round(v, 3) for v in mean_tip],
    "mean_tip_displacement_m": round(math.dist(tip_start, mean_tip), 3),
    "tip_spread": round(
        sum(math.dist(t, mean_tip) for t in tips) / len(tips), 3),
    "tube_vertices": len(hair.tube_mesh(children_per_guide=3).vertices),
}


# ---------------------------------------------------------- determinism
def sim_hash():
    j = jelly_cube(size=1.0, at=(0, 0, 1.8), resolution=3)
    h = hair_cap(guides=20, wind=(2.0, 0.5, 0), clump=0.5)
    for _ in range(24):
        j.step(1 / 24, substeps=10)
        h.step(1 / 24, substeps=10)
    blob = repr((j.positions, h.strands())).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


out["determinism"] = {"hash_run1": sim_hash(), "hash_run2": sim_hash()}
assert out["determinism"]["hash_run1"] == out["determinism"]["hash_run2"]

# ---------------------------------------------------------- contact sheet
from PIL import Image, ImageDraw

sheet = Image.new("RGB", (PANEL_W * 4, PANEL_H * 4), (20, 20, 20))
draw = ImageDraw.Draw(sheet)
for i, (label, target, distance, drawables) in enumerate(panels):
    img = render_panel(target, distance, drawables)
    x, y = (i % 4) * PANEL_W, (i // 4) * PANEL_H
    sheet.paste(img, (x, y))
    draw.rectangle([x, y, x + 8 + 7 * len(label), y + 18], fill=(0, 0, 0))
    draw.text((x + 5, y + 4), label, fill=(255, 255, 255))
sheet.save(HERE / "cloth_soft_hair_rust.png")
out["sheet"] = {"path": "cloth_soft_hair_rust.png",
                "size": list(sheet.size),
                "panels": [label for label, *_ in panels]}
(HERE / "cloth_soft_hair_rust.json").write_text(
    json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
