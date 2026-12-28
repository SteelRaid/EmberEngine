"""Wave29 Area1 adjudication proof: re-verify 14 rows fresh, light (no render).
Examples are BUILT into real Scene/Camera (not describe-only) to answer the
wave25 rejection (docs execute != starter examples).
Run: python3 proof_wave29_area1.py  (from contrib/ashen_easy)"""
import json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ashen_easy.examples_easy import (check_examples, describe_example,
    example_scene, example_spec, example_spec_json, load_example_spec_json)
from ashen_easy.scene_easy import EasyScene

rows = []
def row(name, api, test, metrics, check):
    rows.append({"row": name, "api": api, "named_test": test,
                 "metrics": metrics, "check": bool(check)})
def built(shape, **kw):
    sc = EasyScene(ground=None); h = sc.add(shape, **kw)
    scene, _ = sc.build(); o = scene.objects[0]
    ext = [round(float(o.mesh.positions[:, i].max()
           - o.mesh.positions[:, i].min()), 4) for i in range(3)]
    return h, ext, o

_, e1, _ = built("box", size=(2, 3, 4)); _, e2, _ = built("cube", size=2)
row("box and cube", "EasyScene.add/.box/.cube", "test_wave26_box_and_cube",
    {"box_extent": e1, "cube_extent": e2}, e1 == [2,3,4] and e2 == [2,2,2])
_, e1, _ = built("cylinder", radius=1, height=3)
_, e2, cone = built("cone", radius=1, height=3)
top = float(abs(cone.mesh.positions[cone.mesh.positions[:,2] > 2.9][:,0]).max())
row("cylinder and cone", "EasyScene.add/.cylinder/.cone",
    "test_wave26_cylinder_and_cone",
    {"cyl_extent": e1, "cone_extent": e2, "cone_top_max_x": round(top,4)},
    e1 == [2,2,3] and e2 == [2,2,3] and top < 0.2)
exts = [built(s, radius=1.5)[1] for s in ("sphere", "ball")]
row("sphere and ball", "EasyScene.add/.sphere/.ball",
    "test_wave26_sphere_and_ball", {"extents": exts},
    all(x == [3,3,3] for x in exts))
sc = EasyScene(ground=None); h = sc.add("box", size=(1,1,1), scale=(2,3,4))
scene, _ = sc.build()
diag = [float(scene.objects[0].transform[i][i]) for i in range(3)]
row("scale xyz", "EasyScene.add(scale=(x,y,z))", "test_wave26_scale_xyz",
    {"height": h, "transform_diag": diag, "spec_scale": sc.spec()["items"][0]["scale"]},
    diag == [2,3,4] and h == 4)
sc = EasyScene(ground=None).box(size=(2,2,2), at=(-3,0,0))
sc.sphere(radius=1, at=(3,1,0)); rep = sc.bounds_report()
row("bounds report", "EasyScene.bounds_report", "test_wave26_bounds_report",
    {"bounds": rep["bounds"], "per_object": len(rep["per_object"]),
     "names": [p["name"] for p in rep["per_object"]]},
    rep["size"] == [8,3,2] and rep["objects"] == 2)
sc = EasyScene(); sc.ground("terracotta"); scene, _ = sc.build()
row("ground color", "EasyScene.ground(color=)", "test_wave26_ground_color",
    {"ground_color": sc.describe()["ground_color"],
     "built_material_color": scene.objects[0].material.color},
    scene.objects[0].material.color == "#bc552c")
sc = EasyScene(); sc.ground("stone", material="glossy"); scene, _ = sc.build()
row("ground material", "EasyScene.ground(material=)", "test_wave26_ground_material",
    {"ground_material": sc.describe()["ground_material"],
     "built_roughness": scene.objects[0].material.roughness},
    scene.objects[0].material.roughness == 0.15)
sc = EasyScene().infinite_ground("sand"); scene, _ = sc.build()
ext = float(scene.objects[0].mesh.positions[:,0].max()
            - scene.objects[0].mesh.positions[:,0].min())
row("infinite ground horizon", "EasyScene.infinite_ground/ground(infinite=True)",
    "test_wave26_infinite_ground_horizon",
    {"ground_size": sc.describe()["ground_size"],
     "horizon_distance": sc.describe()["horizon_distance"],
     "built_extent_x": ext, "ground_z": float(scene.objects[0].position[2])},
    ext == 2000 and sc.describe()["ground_infinite"])
for name in ("map_short", "film_shot", "product", "city"):
    info = describe_example(name)
    scene, cam = example_scene(name).build()  # real starter scene build
    verts = int(sum(len(o.mesh.positions) for o in scene.objects))
    row(f"{name} example", f"examples_easy.example_scene({name!r}).build()",
        f"test_wave26_{name}_example",
        {"objects": info["objects"], "built_scene_objects": len(scene.objects),
         "mesh_parts": info["mesh_parts"], "total_vertices": verts,
         "scene_type": type(scene).__name__, "camera_type": type(cam).__name__,
         "camera_dist": round(math.dist(cam.eye, cam.target), 3),
         "camera": info["camera"], "lighting": info["lighting"],
         "render": info["render"], "shapes": info["shapes"]},
        len(scene.objects) == info["mesh_parts"] > 0 and verts > 0
        and math.dist(cam.eye, cam.target) > 0.5)
text = example_spec_json("city"); loaded = load_example_spec_json(text)
lscene, _ = loaded.build()
row("example spec JSON", "example_spec_json/load_example_spec_json",
    "test_wave26_example_spec_json",
    {"json_bytes": len(text), "roundtrip_equal": json.loads(text) == example_spec("city"),
     "loaded_objects": loaded.describe()["objects"],
     "loaded_built_objects": len(lscene.objects)},
    json.loads(text) == example_spec("city")
    and loaded.describe()["objects"] == describe_example("city")["objects"])
report = check_examples()
row("check all examples", "examples_easy.check_examples",
    "test_wave26_check_all_examples",
    {"ok": report["ok"],
     "per_example": {k: {"ok": v["ok"], "objects": v["objects"],
                         "mesh_parts": v["mesh_parts"],
                         "checks_true": sum(v["checks"].values()),
                         "checks_total": len(v["checks"])}
                     for k, v in report["examples"].items()}},
    report["ok"] and len(report["examples"]) == 4)

out = {"wave": 29, "area": "1 Scene & Objects", "rows": rows,
       "checks_all_true": all(r["check"] for r in rows),
       "heavy_render": False,
       "note": "examples built to real Scene/Camera, not describe-only"}
p = Path(__file__).parent / "proof" / "wave29_area1.json"
p.write_text(json.dumps(out, indent=2) + "\n")
print(p, "rows", len(rows), "all_true", out["checks_all_true"])
for r in rows: print(r["row"], r["check"], json.dumps(r["metrics"])[:160])
