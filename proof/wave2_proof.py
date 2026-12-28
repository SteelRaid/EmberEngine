"""Wave2 proof renders/artifacts: scatter, curves, assets (CLI separate).
Run from repo root (core on PYTHONPATH so scene_easy+curves share one
ashen_core copy; headless needs xvfb-run):
  xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" <venv-python> contrib/ashen_easy/proof/wave2_proof.py
Light: 640x360 renders. Prints JSON counts; writes PNGs + assets_proof.json here.
"""
import json, sys, tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))  # contrib/
from ashen_easy.scatter import forest, rocks, forest_scene, rocks_scene
from ashen_easy.curves import route, extrude_profile, cubic_bezier
from ashen_easy.scene_easy import EasyScene, make_material, render_png
from ashen_easy import assets as A

out = {}

# --- SCATTER: forest + rocks preset scenes -> real Ashen renderer
f = forest(count=60, seed=7)
out["scatter_forest"] = {"instances": len(f.instances),
                         "variants": dict(Counter(i.variant for i in f.instances))}
render_png(forest_scene(count=60, seed=7), str(HERE / "scatter_forest.png"), 640, 360)
r = rocks(count=40, seed=11)
out["scatter_rocks"] = {"instances": len(r.instances),
                        "variants": dict(Counter(i.variant for i in r.instances))}
render_png(rocks_scene(count=40, seed=11), str(HERE / "scatter_rocks.png"), 640, 360)

# --- CURVES: route ribbon + bezier tube + extruded house profile -> core meshes
road = route([(-9, -4), (-3, 1), (3, -1), (9, 4)], smooth=True)
ribbon = road.ribbon(width=2.4)
arc = cubic_bezier((-6, 5, 0), (-6, 5, 5), (6, 5, 5), (6, 5, 0))
arc_route = route(arc.sample(25))
tube = arc_route.tube(radius=0.18)
house = extrude_profile([(-1.4, 0), (1.4, 0), (1.4, 1.6), (0, 2.6), (-1.4, 1.6)], depth=1.8)
easy = EasyScene(lighting="morning", ground="sage", ground_size=26,
                 camera="hero", target=(0, 0, 1.0), distance=17)
scene, camera = easy.build()
scene.add(ribbon.to_ashen_mesh(), make_material(color="charcoal"), (0, 0, 0.02), casts_shadow=False)
scene.add(tube.to_ashen_mesh(), make_material("copper"), (0, 0, 0))
scene.add(house.to_ashen_mesh(), make_material(color="terracotta"), (0, 5, 0))
render_png((scene, camera), str(HERE / "curves.png"), 640, 360)
out["curves"] = {"road_length_m": round(road.length, 2),
                 "ribbon_faces": ribbon.face_count, "tube_faces": tube.face_count,
                 "house_faces": house.face_count, "arc_length_m": round(arc.length(), 2)}

# --- ASSETS: catalog the proof PNGs + fixtures, pack/verify/unpack/relink
with tempfile.TemporaryDirectory() as d:
    root = Path(d) / "lib"; (root / "textures").mkdir(parents=True); (root / "models").mkdir()
    for png in ("scatter_forest.png", "curves.png"):
        (root / "textures" / png).write_bytes((HERE / png).read_bytes())
    (root / "models" / "house.obj").write_text("o house\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    (root / "models" / "house.png").write_bytes((HERE / "scatter_rocks.png").read_bytes())
    lib = A.catalog(root)
    found = [a.name for a in lib.search("scatter forest", type="texture")]
    pack = Path(d) / "wave2.ashenpack"
    A.make_pack(lib, pack, name="Wave2 Proof", author="ashen_easy")
    verify = A.verify_pack(pack)
    unpacked = A.unpack_pack(pack, Path(d) / "unpacked")
    # relink: move one file away, fix_missing must find it in backup dir
    lib.save()
    moved = root / "textures" / "curves.png"
    backup = Path(d) / "backup"; backup.mkdir(); moved.rename(backup / "curves.png")
    report = A.fix_missing(root / A.CATALOG_FILENAME, search_in=[backup])
    out["assets"] = {"catalogued": sorted(a.name for a in lib),
                     "search_scatter_forest": found,
                     "pack_bytes": pack.stat().st_size,
                     "verify_ok": verify.get("ok") if isinstance(verify, dict) else bool(verify),
                     "unpacked_assets": len(list(unpacked)) if hasattr(unpacked, "__iter__") else str(unpacked),
                     "relink_report": {k: v for k, v in (report.items() if isinstance(report, dict) else [])
                                       if k in ("ok", "missing", "relinked", "ambiguous")}}
(HERE / "assets_proof.json").write_text(json.dumps(out["assets"], indent=2, default=str))
print(json.dumps(out, indent=2, default=str))
