"""Wave4 proof: XPBD soft body (jelly/ball/plastic) + hair dynamics.

Run from repo root (headless needs xvfb-run):
  xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" python3 \
      contrib/ashen_easy/proof/soft_hair_proof.py

Light: 8 panels at 480x270 stitched to soft_hair.png + soft_hair.json
with measured numbers. Every panel is the real Ashen renderer;
shapes come from the real soft_hair simulations.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))          # contrib/
from ashen_easy.scene_easy import EasyScene, Mesh, make_material, render_png
from ashen_easy.soft_hair import hair_cap, jelly_cube, soft_ball

PANEL_W, PANEL_H = 480, 270
out, panels = {}, []


def render(label, easy, extra=()):
    scene, camera = easy.build()
    for mesh, material in extra:
        scene.add(mesh, material, (0, 0, 0), casts_shadow=True)
    path = HERE / f"_sh_panel_{len(panels):02d}.png"
    render_png((scene, camera), str(path), PANEL_W, PANEL_H)
    panels.append((label, path))


def core_mesh(data):
    """MeshData -> scene_easy's core Mesh (curves.to_ashen_mesh loads a
    second copy of ashen_core.scene, whose Mesh scene.add rejects)."""
    import numpy as np
    pos, nor = [], []
    for face, normal in zip(data.faces, data.flat_normals()):
        for i in face:
            pos.append(data.vertices[i])
            nor.append(normal)
    return Mesh(np.asarray(pos, dtype="f4"), np.asarray(nor, dtype="f4"))


def scene(target=(0, 0, 1.0), distance=7.5, lighting="morning"):
    return EasyScene(lighting=lighting, ground="sage", ground_size=26,
                     camera="hero", target=target, distance=distance)


def height(b):
    lo, hi = b.bounds()
    return hi[2] - lo[2]


# ------------------------------------------------ jelly drop sequence
jelly = jelly_cube(size=1.3, at=(0, 0, 2.3), resolution=4)
min_h, min_vol = 9.9, 9.9
for target in (0.0, 0.55, 0.85, 1.7):
    while jelly.time < target - 1e-9:
        jelly.step(1 / 24, substeps=15)
        min_h = min(min_h, height(jelly))
        min_vol = min(min_vol, abs(jelly.volume()) / jelly.rest_volume)
    if target < 1.7:
        render(f"jelly cube t={target:.2f}s h={height(jelly):.2f}",
               scene(), [(core_mesh(jelly.mesh_data()), make_material(color="teal"))])
out["jelly"] = {"particles": jelly.particle_count,
                "springs": len(jelly.springs),
                "rest_height": 1.3, "min_height": round(min_h, 3),
                "min_volume_ratio": round(min_vol, 3),
                "settled_height": round(height(jelly), 3)}

# ------------------------------------------------ plastic vs elastic
pair = []
for x, kw, color in ((-1.1, {}, "teal"),
                     (1.1, {"plastic_yield": 0.05, "plastic_rate": 1.0}, "red")):
    body = jelly_cube(size=1.1, at=(x, 0, 3.0), resolution=3,
                      velocity=(0, 0, -4), **kw)
    for _ in range(72):
        body.step(1 / 24, substeps=12)
    pair.append((body, color))
render("elastic (teal) vs plastic dent (red)", scene(),
       [(core_mesh(b.mesh_data()), make_material(color=c)) for b, c in pair])
out["plastic"] = {"elastic_height": round(height(pair[0][0]), 3),
                  "plastic_height": round(height(pair[1][0]), 3)}

# ------------------------------------------------ goal + volume (measured)
goal = jelly_cube(size=1.0, at=(0, 0, 3), resolution=3, gravity=(0, 0, 0),
                  ground_z=None, goal_stiffness=0.9)
goal.move_goal((1.5, 0, 0))
for _ in range(36):
    goal.step(1 / 24, substeps=8)
out["goal"] = {"goal_dx": 1.5, "centroid_dx": round(goal.centroid()[0], 3)}

vol = {}
for name, vs in (("volume_off", 0.0), ("volume_on", 1.0)):
    b = jelly_cube(size=1.2, at=(0, 0, 2.0), resolution=3, volume_stiffness=vs)
    worst = 1.0
    for _ in range(36):
        b.step(1 / 24, substeps=12)
        worst = min(worst, abs(b.volume()) / b.rest_volume)
    vol[name] = round(worst, 3)
out["volume_preserve_min_ratio"] = vol

# ------------------------------------------------ soft ball on sphere
ball = soft_ball(radius=0.75, at=(0, 0, 2.1), friction=0.95, damping=1.2)
ball.add_sphere((0, 0, 0.5), radius=0.5)
ball_min = 9.9
for _ in range(60):
    ball.step(1 / 24, substeps=12)
    ball_min = min(ball_min, height(ball))
easy = scene()
easy.sphere(radius=0.5, at=(0, 0, 0), color="stone", material="stone")
render("soft ball draped on sphere", easy,
       [(core_mesh(ball.mesh_data()), make_material(color="gold"))])
out["soft_ball"] = {"particles": ball.particle_count,
                    "min_height": round(ball_min, 3),
                    "settled_height": round(height(ball), 3),
                    "centroid_z": round(ball.centroid()[2], 3)}

# ------------------------------------------------ hair: calm / wind / clump
def hair_panel(label, hair, children=3, color="brown"):
    easy = scene(target=(0, 0, 1.45), distance=5.2, lighting="noon")
    easy.sphere(radius=hair.radius, at=(hair.center[0], hair.center[1],
                                        hair.center[2] - hair.radius),
                color="sand", material="matte")
    render(label, easy, [(core_mesh(hair.tube_mesh(radius=0.02,
                                 children_per_guide=children)),
        make_material(color=color))])


def spread(h):
    tips, mean = h.tips(), h.stats()["mean_tip"]
    return sum(math.dist(t, mean) for t in tips) / len(tips)


hair_out = {}
for name, kw in (("calm", {"clump": 0.3}),
                 ("wind", {"clump": 0.0, "wind": (4.5, 1.5, 0)}),
                 ("clumped", {"clump": 1.0, "wind": (4.5, 1.5, 0)})):
    h = hair_cap(guides=48, length=1.15, **kw)
    for _ in range(42):
        h.step(1 / 24, substeps=10)
    hair_panel(f"hair {name} (guides+children tubes)", h)
    hair_out[name] = {"mean_tip": [round(v, 3) for v in h.stats()["mean_tip"]],
                      "tip_spread": round(spread(h), 3)}
    if name == "clumped":
        mesh = h.tube_mesh(radius=0.02, children_per_guide=3)
        hair_out["tubes"] = {"strands": 48 + 144,
                             "vertices": len(mesh.vertices),
                             "faces": len(mesh.faces)}
out["hair"] = hair_out

# determinism
def jelly_hash():
    j = jelly_cube(size=1.0, at=(0, 0, 1.8), resolution=3)
    for _ in range(24):
        j.step(1 / 24, substeps=10)
    return hashlib.sha256(repr(j.positions).encode()).hexdigest()[:16]


out["determinism"] = {"jelly_hash_run1": jelly_hash(),
                      "jelly_hash_run2": jelly_hash()}

# ------------------------------------------------ contact sheet
from PIL import Image, ImageDraw

sheet = Image.new("RGB", (PANEL_W * 4, PANEL_H * 2), (20, 20, 20))
draw = ImageDraw.Draw(sheet)
for i, (label, path) in enumerate(panels):
    img = Image.open(path)
    x, y = (i % 4) * PANEL_W, (i // 4) * PANEL_H
    sheet.paste(img, (x, y))
    draw.rectangle([x, y, x + 8 + 7 * len(label), y + 18], fill=(0, 0, 0))
    draw.text((x + 5, y + 4), label, fill=(255, 255, 255))
    path.unlink()
sheet.save(HERE / "soft_hair.png")
out["sheet"] = {"path": "soft_hair.png", "size": list(sheet.size),
                "panels": [label for label, _ in panels]}
(HERE / "soft_hair.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
