"""Wave-5 proof: real 3D text glyphs (font outline extrusion).

Builds beveled gold "ASHEN" + copper "O8%" through the public scene
API (shape="text"), renders with the real Ashen renderer when
moderngl is available (else a labelled software raster of the same
mesh), asserts measured geometry, writes proof/text3d.png + .json
+ text3d_ashen.obj:

    python3 proof_text3d.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashen_easy import EasyScene, check, render_png, text_object  # noqa: E402

HERE = Path(__file__).resolve().parent
PROOF = HERE / "proof"


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.time()
    title = text_object("ASHEN", size=1.4, depth=0.35, bevel=0.03,
                        bevel_segments=3)
    holes = text_object("O8%", size=1.0, depth=0.3, bevel=0.02)
    assert title.mesh.signed_volume() > 0 and holes.mesh.signed_volume() > 0
    assert sum(len(v) for v in title.mesh.groups.values()) \
        == title.mesh.face_count
    title.save_obj(PROOF / "text3d_ashen.obj")

    spec = {"items": [
        {"shape": "text", "text": "ASHEN", "size": 1.4, "depth": 0.35,
         "bevel": 0.03, "color": "gold", "material": "metal",
         "at": [0, 0, 1.35]},
        {"shape": "text", "text": "O8%", "size": 1.0, "depth": 0.3,
         "bevel": 0.02, "color": "copper", "material": "metal",
         "at": [0, 0, 0.15]},
    ]}
    verdict = check(spec)
    assert verdict["ok"], verdict

    scene = EasyScene(lighting="studio", camera="hero",
                      target=(0, 0, 1.1), distance=10.5)
    scene.text("ASHEN", size=1.4, depth=0.35, bevel=0.03,
               color="gold", material="metal", at=(0, 0, 1.35))
    scene.text("O8%", size=1.0, depth=0.3, bevel=0.02,
               color="copper", material="metal", at=(0, 0, 0.15))
    png = PROOF / "text3d.png"
    try:
        render_png(scene.build(), str(png), width=1100, height=620)
        renderer = "ashen_core Renderer (moderngl)"
    except Exception as exc:                       # no GL stack here
        renderer = f"software raster fallback ({exc.__class__.__name__})"
        _raster(title, holes, png)

    report = {
        "renderer": renderer,
        "check_ok": verdict["ok"],
        "title": title.describe(),
        "holes": holes.describe(),
        "seconds": round(time.time() - t0, 2),
        "artifacts": ["proof/text3d.png", "proof/text3d_ashen.obj"],
    }
    (PROOF / "text3d_proof.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def _raster(title, holes, png):
    """Painter's-algorithm flat-shade of the same meshes (no GL)."""
    import math

    from PIL import Image, ImageDraw

    img = Image.new("RGB", (1100, 620), (24, 26, 34))
    draw = ImageDraw.Draw(img)
    sun = (-0.4, -0.7, 0.6)
    items = [(title, (239, 176, 73), 150), (holes, (184, 115, 51), 430)]
    for obj, base, y_off in items:
        (x0, _y0, z0), (x1, _y1, z1) = obj.bounds()
        scale = min(980 / (x1 - x0), 240 / (z1 - z0))
        faces = []
        for f in obj.mesh.faces:
            pts = [obj.mesh.vertices[i] for i in f]
            # slight 3/4 view: shift x by depth so extrusion reads
            proj = [(550 + (p[0] - (x0 + x1) / 2) * scale + p[1] * scale * 0.35,
                     y_off - (p[2] - z0) * scale + p[1] * scale * 0.18)
                    for p in pts]
            a, b, c = pts
            n = ((b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]),
                 (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]),
                 (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            ln = math.sqrt(sum(v * v for v in n)) or 1.0
            light = max(0.15, sum(n[i] / ln * sun[i] for i in range(3)))
            faces.append((sum(p[1] for p in pts), proj,
                          tuple(int(v * light) for v in base)))
        for _depth, proj, colour in sorted(faces, reverse=True):
            draw.polygon(proj, fill=colour)
    img.save(png)


if __name__ == "__main__":
    main()
