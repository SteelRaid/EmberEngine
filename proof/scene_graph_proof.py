"""Scene-graph proof: hierarchy + collections + slots + indexed UV mesh +
save/load, rendered with the REAL Ashen renderer from the RELOADED file.

    xvfb-run -a /path/to/venv/bin/python contrib/ashen_easy/proof/scene_graph_proof.py
    # needs moderngl (see contrib/linux/LINUX.md); without it, counts and
    # the saved scene are still written and render is reported skipped.

Writes scene_graph_proof.png / .scene.json / .json beside this file.
Scene: Rig (rotated empty) parents Crate (terracotta, gold top via slot 1)
and Ball; Props collection (lapis column) instanced once more; a big red
box sits in a hidden collection and must NOT appear.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy import EasyError, SceneGraph, render_png  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def build():
    g = SceneGraph(name="SceneGraphProof", lighting="sunset")
    g.create_collection("Props")
    g.create_collection("Hidden", hide_render=True)
    g.add_empty("Rig", rotate=(0, 0, 25))
    g.add_box("Crate", size=(1.5, 1.5, 1.5), at=(1.9, 0, 0), parent="Rig",
              color="terracotta", collection="Props")
    g.add_slot("Crate", "gold")
    g.assign_faces("Crate", [1], slot=1)  # top face only
    g.add_sphere("Ball", radius=0.75, at=(-1.9, 0, 0), parent="Rig",
                 material="glossy", color="teal")
    g.add_cylinder("Column", radius=0.35, height=2.6, at=(0, 2.6, 0),
                   color="lapis", collection="Props")
    g.unlink_object("Column", "Scene Collection")
    g.instance_collection("PropsCopy", "Props", at=(-5.5, 1.5, 0))
    g.add_box("SecretRedBox", size=(3, 3, 3), at=(0, 0, 0), color="red",
              collection="Hidden")
    g.unlink_object("SecretRedBox", "Scene Collection")
    g.add_camera("Hero", at=(7, -10, 5.5), target=(-0.8, 0.5, 0.8), fov=42)
    return g


def main():
    graph = build()
    scene_path = os.path.join(HERE, "scene_graph_proof.scene.json")
    graph.save(scene_path)
    loaded = SceneGraph.load(scene_path)
    assert loaded.to_dict() == graph.to_dict(), "save/load round-trip differs"
    assert loaded.check()["ok"], loaded.check()
    evaluated = [e.name for e in loaded.evaluate()]
    assert "SecretRedBox" not in evaluated, evaluated
    scene, camera = loaded.build_core(ground="sand")
    report = {
        "describe": loaded.describe(),
        "evaluated": evaluated,
        "core_objects": len(scene.objects),
        "core_materials": sorted(o.material.color for o in scene.objects),
        "roundtrip_exact": True,
        "hidden_object_absent": True,
        "render": "skipped (moderngl/display unavailable)",
    }
    png_path = os.path.join(HERE, "scene_graph_proof.png")
    try:
        render_png((scene, camera), png_path, width=960, height=540)
        report["render"] = "real ashen_core Renderer 960x540"
        report["png_bytes"] = os.path.getsize(png_path)
        try:
            from PIL import Image
            img = Image.open(png_path).convert("RGB")
            colors = img.getcolors(maxcolors=1 << 22)
            report["unique_colors"] = len(colors)
            report["goldish_pixels"] = sum(
                n for n, (r, gg, b) in colors if r > 150 and gg > 90 and b < 110)
            report["strong_red_pixels"] = sum(
                n for n, (r, gg, b) in colors if r > 140 and gg < 70 and b < 70)
        except Exception as exc:  # stats only; render itself already proven
            report["pixel_stats_error"] = str(exc)
    except EasyError as exc:
        report["render_error"] = str(exc)
    with open(os.path.join(HERE, "scene_graph_proof.json"), "w") as handle:
        json.dump(report, handle, indent=1)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
