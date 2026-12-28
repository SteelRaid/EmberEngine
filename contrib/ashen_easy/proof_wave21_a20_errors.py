"""Wave21 A20 proof: per-axis scale + structured self-fix errors (sub3).

    PYTHONPATH=contrib python3 contrib/ashen_easy/proof_wave21_a20_errors.py

No GPU: the PNG is CPU-rendered by ashen_easy.passes.render_passes from
the real make_scene() output. Writes proof/wave21_a20_errors.json +
proof/wave21_a20_errors.png. Exit 0 only if every assert holds:

* scale [x,y,z] (CHEAT_SHEET section 3, rejected by check() in wave20)
  now passes check()/preview()/make_scene(), bounds scale per-axis,
  and the core transform diagonal carries the exact vector;
* a typo spec yields specific structured errors (exact-field where,
  concrete fix, paste-able try_this), fix_spec() repairs the typos,
  and the repaired spec renders: uniform sphere vs [1.3,0.15,1.3]
  gold disc vs [0.45,0.45,1.6] tall sphere, pixel-counted by object id;
* fix_spec() never guesses: midnight lighting + zero scale component
  stay structured errors.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from ashen_easy import check, fix_spec, make_scene, preview  # noqa: E402
from ashen_easy.passes import render_passes  # noqa: E402

BROKEN = {
    "lighting": "sunset", "ground": "sand", "camera": "hero",
    "target": [0, 0, 1.0], "distance": 10,
    "items": [
        {"shape": "box", "size": [5, 2.4, 0.4], "color": "terracotta",
         "name": "plinth"},
        {"shape": "sphre", "radius": 0.8, "at": [-1.8, 0, 0.4],
         "colour": "teal", "material": "glossy", "name": "uniform"},
        {"shape": "sphere", "radius": 0.8, "at": [0, 0, 0.4],
         "scale": [1.3, 0.15, 1.3], "material": "gold", "name": "disc"},
        {"shape": "sphere", "radius": 0.8, "at": [1.8, 0, 0.4],
         "scale": [0.45, 0.45, 1.6], "color": "lapis",
         "material": "glossy", "name": "tall"},
    ],
}


def main():
    report = {"wave": 21, "agent": "A20", "sub": 3,
              "topic": "structured self-fix errors + per-axis scale"}

    before = check(BROKEN)
    assert not before["ok"] and len(before["errors"]) == 2, before
    for err in before["errors"]:
        assert set(err) == {"code", "what", "where", "fix", "try_this",
                            "message"}, err
        assert all(err.values()), err
        assert "edit the spec as the message says" not in err["fix"]
    report["errors_before"] = before["errors"]

    fixed = fix_spec(BROKEN)
    assert fixed["ok"], fixed
    assert len(fixed["applied"]) == 2, fixed["applied"]
    report["applied"] = fixed["applied"]
    spec = fixed["spec"]
    report["spec"] = spec
    assert check(spec)["ok"]

    plan = preview(spec)
    report["preview_bounds"] = plan["bounds"]
    report["scene_objects"] = plan["scene_objects"]

    scene, camera = make_scene(spec)
    diags = [[round(float(v), 6) for v in obj.transform.diagonal()]
             for obj in scene.objects]
    report["transform_diagonals"] = diags
    assert diags[3] == [1.3, 0.15, 1.3], diags   # gold disc, exact vector
    assert diags[4] == [0.45, 0.45, 1.6], diags  # tall sphere

    # fix_spec never guesses; bad scale stays a structured error.
    stubborn = fix_spec({"lighting": "midnight", "items": [
        {"shape": "sphere", "scale": [1, 0, 1]}]})
    assert not stubborn["ok"] and stubborn["applied"] == []
    codes = {e["code"]: e["where"] for e in stubborn["errors"]}
    assert codes == {"E_UNKNOWN_LIGHTING_PRESET": "lighting",
                     "E_BAD_SCALE": "items[0].scale"}, codes
    report["never_guesses"] = stubborn["errors"]

    result = render_passes((scene, camera), width=960, height=540,
                           names=["ground", "plinth", "uniform",
                                  "disc", "tall"])
    import numpy as np
    from PIL import Image
    rgb = np.clip(result.color[:, :, :3], 0, None) ** (1 / 2.2)
    img = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype("uint8"))
    png = os.path.join(HERE, "proof", "wave21_a20_errors.png")
    os.makedirs(os.path.dirname(png), exist_ok=True)
    img.save(png)

    pixels = {}
    for entry in result.objects:
        mask = result.object_id == entry["id"]
        ys, xs = np.nonzero(mask)
        pixels[entry["name"]] = {
            "pixels": int(mask.sum()),
            "bbox_w": int(xs.max() - xs.min() + 1) if len(xs) else 0,
            "bbox_h": int(ys.max() - ys.min() + 1) if len(ys) else 0,
        }
    report["object_pixels"] = pixels
    assert pixels["disc"]["pixels"] > 1000, pixels
    assert pixels["tall"]["bbox_h"] > 2 * pixels["tall"]["bbox_w"], pixels
    assert pixels["uniform"]["bbox_h"] > pixels["tall"]["bbox_w"], pixels

    with open(png, "rb") as fh:
        blob = fh.read()
    report["png"] = {"file": "wave21_a20_errors.png",
                     "width": img.width, "height": img.height,
                     "bytes": len(blob),
                     "sha256": hashlib.sha256(blob).hexdigest()}
    report["ok"] = True
    out = os.path.join(HERE, "proof", "wave21_a20_errors.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("WAVE21_A20_OK", out)
    print(json.dumps({"applied": report["applied"],
                      "object_pixels": pixels, "png": report["png"]},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
