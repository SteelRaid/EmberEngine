"""wave38 EASY-API proof: unseen 5s film, object animation, docs only.

Written from contrib/ashen_easy/CHEAT_SHEET.md + EXAMPLES.md alone
(§7 animate dicts). Harbour crane at sunset: the jib sweeps, a purple
crate glides + spins down to the dock, a boat (hull+mast+sail, same
animate copied) crosses bobbing, the sun grows, a copper ring spins.
Camera pushes in at the same time. Run from the repo root with the
renderer Python:

    PYTHONPATH=contrib xvfb-run -a .venv-ember/bin/python \
        contrib/ashen_easy/proof/wave38_easy_film.py

Writes wave38_easy_film.mp4/.json, wave38_easy_contact.png and
wave38_easy_result.json next to this file; asserts the purple crate's
pixel centroid actually travels across the frame.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BOAT = {"move": [5.5, 0, 0], "bob": 0.12, "cycles": 3, "easing": "linear"}

FILM = {
    "name": "wave38 harbour crane",
    "lighting": "sunset", "ground": "teal", "ground_size": 34,
    "camera": "hero", "distance": 13.5, "target": [0, 0.4, 1.3],
    "video": {"seconds": 5, "fps": 24, "width": 640, "height": 360,
              "move": "push"},
    "items": [
        {"shape": "box", "size": [9, 3, 0.4], "at": [0, 1.4, 0],
         "color": "brown", "name": "dock"},
        {"shape": "column", "radius": 0.22, "height": 3.4,
         "at": [-2.6, 1.4, 0.4], "material": "stone", "name": "crane_post"},
        {"shape": "box", "size": [4.8, 0.28, 0.28], "at": [-2.6, 1.4, 3.75],
         "color": "charcoal", "name": "crane_jib",
         "animate": {"spin": -55}},
        {"shape": "box", "size": [0.9, 0.9, 0.9], "at": [-2.6, 1.4, 2.3],
         "color": "purple", "name": "crate",
         "animate": {"to": [2.2, 0.7, 0.4], "spin": 120,
                     "when": [0.5, 4.5]}},
        {"shape": "prism", "profile": [[-1.1, 0], [1.1, 0], [0.7, 0.55],
                                       [-0.7, 0.55]],
         "depth": 0.8, "at": [-3.6, -1.9, 0.05], "color": "lapis",
         "name": "boat_hull", "animate": dict(BOAT)},
        {"shape": "cylinder", "radius": 0.06, "height": 1.7,
         "at": [-3.6, -1.9, 0.55], "color": "brown", "name": "boat_mast",
         "animate": dict(BOAT)},
        {"shape": "prism", "profile": [[0, 0], [0.95, 0.15], [0, 1.45]],
         "depth": 0.06, "at": [-3.6, -1.9, 0.7], "color": "cream",
         "name": "boat_sail", "animate": dict(BOAT)},
        {"shape": "sphere", "radius": 0.55, "at": [3.9, 4.6, 3.7],
         "material": "gold", "name": "sun",
         "animate": {"grow": 1.35, "bob": 0.15}},
        {"shape": "torus", "radius": 0.65, "tube": 0.18,
         "at": [0.2, 3.0, 2.7], "rotate": [90, 0, 0],
         "material": "copper", "name": "ring",
         "animate": {"spin": [0, 360, 0]}},
        {"shape": "column", "radius": 0.34, "height": 2.8,
         "at": [4.3, 2.7, 0], "color": "cream", "name": "lighthouse"},
        {"shape": "cone", "radius": 0.5, "height": 0.8,
         "at": [4.3, 2.7, 2.8], "color": "terracotta",
         "name": "lighthouse_roof"},
    ],
}


def main():
    from ashen_easy import check, make_video
    from ashen_easy.golden import plan_video

    report = check(FILM)
    assert report["ok"], report["errors"]
    plan = plan_video(FILM, os.path.join(HERE, "wave38_easy_film.mp4"))
    assert plan["frames"] == 120 and plan["animated_items"] == 7, plan
    with open(os.path.join(HERE, "wave38_easy_film.json"), "w") as fh:
        json.dump(FILM, fh, indent=2)
    result = make_video(FILM, os.path.join(HERE, "wave38_easy_film.mp4"))
    print("video:", result)

    # Pixel proof the objects (not only the camera) moved: extract
    # first/middle/last frames, contact-sheet them, and track the red
    # crate's centroid (purple: blue~red, both >> green) across the film.
    from PIL import Image
    frames = []
    for label, at in (("f0", 0.1), ("f60", 2.5), ("f119", 4.9)):
        path = os.path.join(HERE, f"wave38_easy_{label}.png")
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error",
                        "-y", "-ss", str(at), "-i", result["out"],
                        "-frames:v", "1", path], check=True)
        frames.append((label, Image.open(path).convert("RGB")))
    sheet = Image.new("RGB", (640 * 3, 360))
    centroids, prev = {}, None
    diffs = []
    for i, (label, img) in enumerate(frames):
        sheet.paste(img, (640 * i, 0))
        px = img.load()
        xs = [x for y in range(360) for x in range(640)
              if px[x, y][2] > 80 and 0.7 * px[x, y][2] < px[x, y][0]
              < 1.05 * px[x, y][2] and px[x, y][0] > 1.3 * px[x, y][1]]
        centroids[label] = {"crate_px": len(xs),
                            "centroid_x": round(sum(xs) / len(xs), 1)
                            if xs else None}
        if prev is not None:
            a, b = prev.tobytes(), img.tobytes()
            diffs.append(round(sum(abs(p - q) for p, q in zip(a, b))
                               / len(a), 2))
        prev = img
    sheet.save(os.path.join(HERE, "wave38_easy_contact.png"))
    travel = centroids["f119"]["centroid_x"] - centroids["f0"]["centroid_x"]
    # f0 crate hangs in the crane's shadow: few lit purple pixels, but
    # its centroid is still tracked; by f60/f119 it is fully lit.
    assert centroids["f0"]["crate_px"] > 5, centroids
    assert centroids["f119"]["crate_px"] > 100, centroids
    assert travel > 80, f"crate centroid barely moved: {centroids}"
    out = {"plan": plan, "result": result, "animated": report["animated"],
           "crate_centroids": centroids, "crate_travel_px": round(travel, 1),
           "mean_abs_frame_diff": diffs}
    with open(os.path.join(HERE, "wave38_easy_result.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
