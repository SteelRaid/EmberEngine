"""Wave17 docs-only film: observatory at dusk, from GOLDEN.md+CHEAT_SHEET.md only (<=30 lines).
Run: xvfb-run -a /tmp/ashen-venv/bin/python contrib/ashen_easy/wave17_easy_film.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ashen_easy import check, describe, make_scene, make_video, preview, render_png

spec = {"name": "observatory-dusk", "lighting": "dramatic", "ground": "charcoal",
        "ground_size": 60, "camera": {"view": "low", "distance": 14, "target": [0, 0, 2.2]},
        "items": [
            {"shape": "cylinder", "radius": 2.6, "height": 0.4, "material": "stone", "name": "plinth"},
            {"shape": "cylinder", "radius": 1.9, "height": 2.2, "at": [0, 0, 0.4], "color": "cream", "texture": "brick"},
            {"shape": "torus", "radius": 1.95, "tube": 0.14, "at": [0, 0, 2.6], "material": "copper"},
            {"shape": "sphere", "radius": 1.85, "at": [0, 0, 2.45], "material": "silver", "name": "dome"},
            {"shape": "cylinder", "radius": 0.34, "height": 2.6, "at": [0.9, -0.7, 3.4],
             "rotate": [48, 0, -18], "material": "glossy", "color": "lapis", "name": "telescope"},
            {"shape": "cylinder", "radius": 0.42, "height": 0.35, "at": [1.62, -2.15, 4.95],
             "rotate": [48, 0, -18], "material": "gold"},
            {"shape": "column", "radius": 0.22, "height": 2.4, "at": [-3.4, -1.6, 0], "material": "stone"},
            {"shape": "column", "radius": 0.22, "height": 2.4, "at": [3.4, -1.6, 0], "material": "stone"},
            {"shape": "box", "size": [7.6, 0.7, 0.35], "at": [0, -1.6, 2.4], "material": "wood", "name": "beam"},
            {"shape": "sphere", "radius": 0.3, "at": [-2.9, -2.9, 0], "material": "mirror"},
            {"shape": "vase", "radius": 0.4, "height": 1.0, "at": [2.9, -2.9, 0], "color": "teal"}],
        "video": {"seconds": 1, "fps": 8, "width": 480, "height": 270, "move": "orbit"}}
assert check(spec)["ok"], check(spec)
print(preview(spec)["scene_objects"], "objects;", describe(spec)["labels"])
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proof"); os.makedirs(out, exist_ok=True)
print(render_png(make_scene(spec), os.path.join(out, "wave17_easy_film.png"), 960, 540))
print(make_video(spec, os.path.join(out, "wave17_easy_film.mp4")))
