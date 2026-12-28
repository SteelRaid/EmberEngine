"""Wave19 A01 hero proof: modifier stack + collections/linking, 720p.

Scene built only through the new API: radial array (object offset) of
pillars, twisted+displaced tower, subdivided/bent/solidified shell,
screw vase, boolean-carved block, cast cube, lattice box, exploded
sphere, wireframe cage -- plus a lamp kit linked from a saved library
scene twice (one library override), instanced once more as a
collection instance. Renders hero + all-modifiers-off at 1280x720 and
asserts the pixel diff, exact evaluated counts and linking state.

Run: xvfb-run -a /tmp/ashen18-venv/bin/python proof_wave19_a01_hero.py
"""
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ashen_easy import SceneGraph, render_png  # noqa: E402
from ashen_easy.mesh_ops import is_closed, mesh_volume  # noqa: E402

OUT = HERE / "proof"
OUT.mkdir(exist_ok=True)


def build_library():
    lib = SceneGraph("LampKitScene", lighting="sunset")
    lib.create_collection("LampKit", color_tag="yellow")
    lib.add_cylinder("Post", radius=0.07, height=1.7, sides=12,
                     collection="LampKit", color="#2b2f36")
    lib.add_sphere("Globe", radius=0.26, segments=20, rings=14,
                   at=(0, 0, 1.7), parent="Post", collection="LampKit",
                   color="#e8b64c")
    lib.add_modifier("Globe", "displace", strength=0.015, seed=5,
                     noise_scale=4)
    path = OUT / "wave19_a01_library.scene.json"
    lib.save(str(path))
    return path


def build_hero(library_path):
    g = SceneGraph("Wave19A01Hero", lighting="morning")
    g.add_camera("Camera", at=(8.0, -10.0, 4.8), target=(0, 0, 1.2), fov=40)

    # radial colonnade: geometry offset from origin + rotating empty
    g.create_collection("Architecture", color_tag="blue")
    g.add_empty("ArrayStep", rotate=(0, 0, 30), collection="Architecture")
    g.add_box("Pillar", size=(0.34, 0.34, 2.6), collection="Architecture",
              color="#c96f4a")
    mesh = g.get_mesh("Pillar")
    mesh.vertices = [(v[0] + 3.1, v[1], v[2]) for v in mesh.vertices]
    g.add_modifier("Pillar", "array", count=12, object_offset="ArrayStep")
    g.add_modifier("Pillar", "mirror", axis="z")  # reflected ring below? no:
    g.set_modifier("Pillar", "Mirror", show_render=False)  # toggle proof

    # twisted, displaced central tower
    g.add_cylinder("Tower", radius=0.85, height=3.4, sides=28,
                   collection="Architecture", color="#31556e")
    g.add_modifier("Tower", "subdivision", levels=2, mode="simple")
    g.add_modifier("Tower", "simple_deform", mode="twist", angle=140)
    g.add_modifier("Tower", "displace", strength=0.05, seed=9,
                   noise_scale=2.2)

    # bent solid shell canopy on the tower
    g.add_plane("Shell", size=(3.6, 2.2), at=(0, 0, 3.55),
                collection="Architecture", color="#d9c9a3")
    g.add_modifier("Shell", "subdivision", levels=3, mode="simple")
    g.add_modifier("Shell", "simple_deform", mode="bend", angle=70,
                   axis="x")
    g.add_modifier("Shell", "solidify", thickness=0.07)

    # screw vase (profile plane revolved)
    g.create_collection("Props", color_tag="green")
    g.add_plane("VaseProfile", size=(0.42, 1.5), at=(-2.4, 2.7, 0),
                collection="Props", color="#7a4a8e")
    vase_mesh = g.get_mesh("VaseProfile")
    vase_mesh.vertices = [(v[0] + 0.55, v[1], v[2])
                          for v in vase_mesh.vertices]
    g.add_modifier("VaseProfile", "screw", steps=40, angle=360)

    # boolean-carved block (operand auto-hidden by the modifier)
    g.add_box("Carved", size=(1.3, 1.3, 1.3), at=(2.6, 2.5, 0),
              collection="Props", color="#4a7a5e")
    g.add_sphere("Cutter", radius=0.55, segments=16, rings=12,
                 at=(2.6, 2.5, 0.65), collection="Props")
    g.add_modifier("Carved", "boolean", object="Cutter", resolution=20)

    # cast / lattice / explode / wireframe studies
    g.add_box("CastCube", size=(0.9, 0.9, 0.9), at=(-3.3, -2.3, 0.1),
              collection="Props", color="#b03a3a")
    g.add_modifier("CastCube", "subdivision", levels=2, mode="simple")
    g.add_modifier("CastCube", "cast", shape="sphere", factor=0.85)
    g.add_box("LatticeBox", size=(0.8, 0.8, 1.3), at=(3.3, -2.3, 0),
              collection="Props", color="#3a6eb0")
    g.add_modifier("LatticeBox", "subdivision", levels=2, mode="simple")
    g.add_modifier("LatticeBox", "lattice", resolution=(2, 2, 3),
                   offsets={"1,1,2": (0.45, 0.2, 0.3), "0,1,2": (0.2, 0, 0.1)})
    g.add_sphere("Exploded", radius=0.45, segments=14, rings=10,
                 at=(0, -4.5, 0.5), collection="Props", color="#e0e4ea")
    g.add_modifier("Exploded", "explode", factor=0.35)
    g.add_box("Cage", size=(1.0, 1.0, 1.0), at=(-4.3, 1.0, 0.2),
              rotate=(0, 0, 25), collection="Props", color="#22262c")
    g.add_modifier("Cage", "wireframe", thickness=0.045)

    # linked lamp kit x2 (one override) + one collection instance
    g.link_collection(str(library_path), "LampKit", name="LampWest")
    g.make_override("Post")
    g.get("Post").transform.location = (-4.2, -2.6, 0)
    east = g.link_collection(str(library_path), "LampKit", name="LampEast")
    east_post = g.libraries["LampEast"]["objects"]["Post"]
    g.make_override(east_post)
    g.get(east_post).transform.location = (4.2, -2.6, 0)
    g.instance_collection("LampInstance", east.name, at=(0, 4.6, 0),
                          rotate=(0, 0, 40))
    return g


def main():
    started = time.time()
    library_path = build_library()
    g = build_hero(library_path)

    checks = {}
    pillar = g.evaluated_mesh("Pillar")
    checks["pillar_faces"] = len(pillar.faces)          # 12 copies x 6
    assert len(pillar.faces) == 72, len(pillar.faces)
    lo, hi = pillar.bounds()
    assert abs(lo[0] + hi[0]) < 0.4 and abs(lo[1] + hi[1]) < 0.4
    shell = g.evaluated_mesh("Shell")
    checks["shell_faces"] = len(shell.faces)
    checks["shell_closed"] = is_closed(shell)
    assert checks["shell_closed"]
    vase = g.evaluated_mesh("VaseProfile")
    checks["vase_faces"] = len(vase.faces)              # 40 steps x 4 edges
    assert len(vase.faces) == 160
    carved = g.evaluated_mesh("Carved")
    checks["carved_volume"] = round(abs(mesh_volume(carved)), 3)
    assert checks["carved_volume"] < 1.3 ** 3
    assert "Cutter" not in [e.name for e in g.evaluate()]
    checks["describe"] = g.describe()
    checks["libraries"] = g.library_status()
    assert checks["libraries"]["LampWest"]["overrides"] == 1
    assert checks["libraries"]["LampEast"]["file_exists"]
    assert g.check()["ok"], g.check()["issues"]
    evaluated_names = [e.name for e in g.evaluate()]
    checks["evaluated"] = evaluated_names
    assert any(n.startswith("LampInstance/") for n in evaluated_names)

    hero_png = OUT / "wave19_a01_hero_720p.png"
    render_png(g.build_core(ground="#5a6b5e"), str(hero_png),
               width=1280, height=720)

    # modifiers-off comparison: same scene, every stack disabled
    for name in g.find_objects(has_modifiers=True):
        for mod in g.modifiers_of(name):
            g.set_modifier(name, mod.name, show_render=False)
    off_png = OUT / "wave19_a01_modifiers_off_720p.png"
    render_png(g.build_core(ground="#5a6b5e"), str(off_png),
               width=1280, height=720)

    from PIL import Image
    import numpy as np
    hero = np.asarray(Image.open(hero_png).convert("RGB"), dtype=int)
    off = np.asarray(Image.open(off_png).convert("RGB"), dtype=int)
    assert hero.shape == (720, 1280, 3), hero.shape
    diff = np.abs(hero - off).max(axis=2)
    checks["diff_pixels_over_16"] = int((diff > 16).sum())
    checks["hero_unique_colors"] = int(
        len(np.unique(hero.reshape(-1, 3), axis=0)))
    assert checks["diff_pixels_over_16"] > 20000, checks
    assert checks["hero_unique_colors"] > 500
    checks["seconds"] = round(time.time() - started, 2)
    (OUT / "wave19_a01_hero.json").write_text(
        json.dumps(checks, indent=1, default=str) + "\n")
    print(json.dumps({k: checks[k] for k in (
        "pillar_faces", "shell_faces", "shell_closed", "vase_faces",
        "carved_volume", "diff_pixels_over_16", "hero_unique_colors",
        "seconds")}, indent=1))
    print("evaluated:", evaluated_names)
    print("OK", hero_png)


if __name__ == "__main__":
    main()
