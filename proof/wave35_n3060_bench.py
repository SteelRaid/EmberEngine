"""Wave35 N3060 budget bench: golden hero 720p x3 + golden film 720p/24f.

Same script for the VM simulation and for Heitik's real Celeron N3060/4GB
first boot (see WAVE35-N3060-SIM.md). Prints one W35JSON line with GL
renderer string, times, peak RSS (self+children), image stats.
Env: EMBER_REPO (default: parent of this file's dir), W35_OUT (default ./w35_out).
"""
import json, os, platform, resource, sys, time
REPO = os.environ.get("EMBER_REPO") or os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "contrib"))
sys.path.insert(0, os.path.join(REPO, "Ashen Core", "src"))
OUT = os.environ.get("W35_OUT") or os.path.join(os.getcwd(), "w35_out")
os.makedirs(OUT, exist_ok=True)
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
}

def rss():
    s = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    c = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    return [round(s, 1), round(c, 1)]

t0 = time.time()
from ashen_easy import check, make_scene, make_video, render_png
res = {"python": platform.python_version(), "machine": platform.machine(),
       "import_s": round(time.time() - t0, 2)}
assert check(spec)["ok"]
try:
    import moderngl
    ctx = moderngl.create_standalone_context()
    res["gl"] = {"renderer": ctx.info.get("GL_RENDERER"),
                 "vendor": ctx.info.get("GL_VENDOR"),
                 "version": ctx.info.get("GL_VERSION")}
    ctx.release()
except Exception as e:
    res["gl"] = {"error": str(e)[:200]}
try:
    res["affinity"] = sorted(os.sched_getaffinity(0))
except Exception:
    res["affinity"] = None
hero_times = []
for i in range(3):
    t = time.time()
    render_png(make_scene(spec), os.path.join(OUT, f"hero720_{i}.png"), 1280, 720)
    hero_times.append(round(time.time() - t, 3))
res["hero720_s"] = hero_times
res["rss_after_hero_mib"] = rss()
from PIL import Image
import numpy as np
img = np.asarray(Image.open(os.path.join(OUT, "hero720_0.png")).convert("RGB"))
res["hero_stats"] = {"size": [int(img.shape[1]), int(img.shape[0])],
                     "unique_colours": int(len(np.unique(img.reshape(-1, 3), axis=0))),
                     "black_frac": round(float((img.max(axis=2) < 8).mean()), 4)}
t = time.time()
v = make_video(spec, os.path.join(OUT, "golden_film_720p.mp4"),
               seconds=2, fps=12, width=1280, height=720, move="orbit")
res["film720_24f_s"] = round(time.time() - t, 2)
res["film_result"] = {k: v[k] for k in v if k in
                      ("ok", "frames", "fps", "seconds", "width", "height", "bytes")}
res["rss_peak_mib_self_children"] = rss()
res["wall_s"] = round(time.time() - t0, 2)
print("W35JSON " + json.dumps(res))
with open(os.path.join(OUT, "w35_result.json"), "w") as f:
    json.dump(res, f, indent=1)
