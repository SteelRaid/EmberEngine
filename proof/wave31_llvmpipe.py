"""Wave31 LLVPIPE proof: REAL engine scene rendered via llvmpipe.

Run (RAM-light, software GL forced):
  LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2 xvfb-run -a \
    env PYTHONPATH=contrib:~/.local/lib/python3.12/site-packages \
    python3 contrib/ashen_easy/proof/wave31_llvmpipe.py
Writes proof/wave31_llvmpipe.png/.json + _variant.png.  The variant
moves/recolours one object through the same engine path; a large
pixel diff proves the image is scene-driven, not a static cube.
"""
import copy, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
CONTRIB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CONTRIB)
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
from ashen_easy.wave27_easyapi import llvmpipe_render

main = llvmpipe_render(os.path.join(HERE, "wave31_llvmpipe.png"),
                       width=640, height=360)
variant_spec = copy.deepcopy(main["spec"])
variant_spec["items"][0]["color"] = "lapis"
variant_spec["items"][0]["at"] = [-1.8, 0, 0.85]
variant = llvmpipe_render(os.path.join(HERE, "wave31_llvmpipe_variant.png"),
                          width=640, height=360, spec=variant_spec)
from PIL import Image
import numpy as np
a = np.asarray(Image.open(main["png"])).astype(int)
b = np.asarray(Image.open(variant["png"])).astype(int)
diff = np.abs(a - b)
out = {
 "row": "llvmpipe render (breadth, wave31)",
 "claim": "real ashen_core engine scene rendered by "
          "ashen_core.renderer.Renderer on Mesa llvmpipe "
          "(LIBGL_ALWAYS_SOFTWARE=1), GL string from the "
          "rendering context itself (Renderer.device)",
 "previous_gap": "standalone moderngl cube + own shader, "
                 "not an engine scene",
 "main": main, "variant": variant,
 "variant_diff": {
   "pixels_differing_pct": round(
       float((diff.max(axis=2) > 8).mean()) * 100, 3),
   "max_channel_diff": int(diff.max()),
   "mean_abs_diff": round(float(diff.mean()), 3)},
 "pass": bool(main["is_llvmpipe"] and main["engine_scene"]
              and main["scene_objects"] >= 5
              and main["scene_triangles"] > 1000
              and main["unique_colors_sampled_step7"] > 200
              and main["nonblack_pct"] > 90
              and float((diff.max(axis=2) > 8).mean()) > 0.01),
}
with open(os.path.join(HERE, "wave31_llvmpipe.json"), "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps({k: out[k] for k in ("pass", "variant_diff")}, indent=1))
print(main["gl_renderer"], "|", main["gl_version"],
      "| objects", main["scene_objects"],
      "tris", main["scene_triangles"],
      "unique(sampled)", main["unique_colors_sampled_step7"],
      "mean", main["mean_rgb"], "bytes", main["bytes"])
