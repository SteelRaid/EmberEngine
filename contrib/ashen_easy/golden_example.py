"""Golden example: a whole scene + video in under 30 lines. Run me:
    python contrib/ashen_easy/golden_example.py   (from the repo root)
Writes proof/golden.png + proof/golden.mp4 next to this file."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ashen_easy import check, describe, make_scene, make_video, preview, render_png

spec = {
    "name": "golden", "lighting": "sunset", "ground": "sand", "camera": "hero",
    "items": [
        {"shape": "box", "size": [2.4, 2.4, 0.5], "color": "terracotta"},
        {"shape": "sphere", "radius": 0.7, "at": [0, 0, 0.5], "material": "gold"},
        {"shape": "column", "radius": 0.28, "height": 2.6, "at": [-2.2, 0.8, 0],
         "material": "stone"},
        {"shape": "column", "radius": 0.28, "height": 2.6, "at": [2.2, 0.8, 0],
         "material": "stone"},
        {"shape": "vase", "radius": 0.45, "height": 1.2, "at": [1.6, -0.9, 0],
         "color": "lapis"},
    ],
    "video": {"seconds": 1, "fps": 8, "width": 320, "height": 180, "move": "orbit"},
}
assert check(spec)["ok"], check(spec)
print(preview(spec)["scene_objects"], "objects;", describe(spec)["labels"])
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proof")
os.makedirs(out, exist_ok=True)
print(render_png(make_scene(spec), os.path.join(out, "golden.png"), 640, 360))
print(make_video(spec, os.path.join(out, "golden.mp4")))
