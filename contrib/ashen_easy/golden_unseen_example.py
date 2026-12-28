"""Unseen lighthouse film shot from GOLDEN.md + CHEAT_SHEET.md only (<=30 lines).
Run: xvfb-run -a /tmp/ashen-venv/bin/python contrib/ashen_easy/golden_unseen_example.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ashen_easy import check, describe, make_scene, make_video, preview, render_png

spec = {"name": "lighthouse-dawn", "lighting": "morning", "ground": "teal", "ground_size": 70,
        "camera": {"view": "low", "distance": 13, "target": [0, 0, 2.4]},
        "items": [
            {"shape": "cylinder", "radius": 2.3, "height": 0.5, "material": "stone", "name": "rock"},
            {"shape": "cylinder", "radius": 0.85, "height": 1.6, "at": [0, 0.4, 0.5], "color": "cream", "texture": "brick"},
            {"shape": "cylinder", "radius": 0.75, "height": 1.4, "at": [0, 0.4, 2.1], "color": "red"},
            {"shape": "cylinder", "radius": 0.65, "height": 1.3, "at": [0, 0.4, 3.5], "color": "cream"},
            {"shape": "torus", "radius": 0.78, "tube": 0.11, "at": [0, 0.4, 4.8], "material": "metal"},
            {"shape": "sphere", "radius": 0.42, "at": [0, 0.4, 4.9], "material": "gold", "name": "lamp"},
            {"shape": "cone", "radius": 0.9, "height": 0.95, "at": [0, 0.4, 5.75], "color": "charcoal"},
            {"shape": "box", "size": [3.6, 1.1, 0.25], "at": [0, -2.7, 0.18], "material": "wood", "name": "dock"},
            {"shape": "column", "radius": 0.09, "height": 0.75, "at": [-1.6, -3.1, 0], "material": "wood"},
            {"shape": "column", "radius": 0.09, "height": 0.75, "at": [1.6, -3.1, 0], "material": "wood"},
            {"shape": "prism", "profile": [[-1.1, 0.45], [1.1, 0.45], [0.7, 0], [-0.7, 0]], "depth": 0.7,
             "at": [3.1, -1.7, 0.05], "rotate": [0, 0, -18], "color": "lapis", "name": "boat"},
            {"shape": "cylinder", "radius": 0.05, "height": 1.7, "at": [3.1, -1.7, 0.4], "material": "wood"},
            {"shape": "prism", "profile": [[0, 0], [0, 1.45], [0.85, 0.15]], "depth": 0.06,
             "at": [3.16, -1.73, 0.55], "color": "white", "name": "sail"}],
        "video": {"seconds": 1, "fps": 8, "width": 480, "height": 270, "move": "push"}}
assert check(spec)["ok"], check(spec)
print(preview(spec)["scene_objects"], "objects;", describe(spec)["labels"])
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proof"); os.makedirs(out, exist_ok=True)
print(render_png(make_scene(spec), os.path.join(out, "golden_unseen.png"), 960, 540))
print(make_video(spec, os.path.join(out, "golden_unseen.mp4")))
