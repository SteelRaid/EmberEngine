"""Wave26 proof AREA 1+2: 34 remaining frozen rows, light diagram only.
Run: python3 proof_wave26_scene_camera.py  (from contrib/ashen_easy)"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ashen_easy.animation import (CameraPose, FollowConstraint,
                                  LookAtConstraint, Shot,
                                  apply_constraints, dolly, orbit)
from ashen_easy.examples_easy import (check_examples, describe_example,
                                      example_spec_json,
                                      load_example_spec_json)
from ashen_easy.scene_easy import VIEW_PRESETS, EasyScene, make_camera
from ashen_easy.timeline import Timeline

t0 = time.time()
rows = []


def row(area, parent, name, api, test, metrics, check):
    rows.append({"area": area, "parent": parent, "row": name, "api": api,
                 "named_test": test, "metrics": metrics,
                 "check": bool(check)})


def built(shape, **kw):
    sc = EasyScene(ground=None)
    h = sc.add(shape, **kw)
    scene, _ = sc.build()
    o = scene.objects[0]
    ext = [round(float(o.mesh.positions[:, i].max()
                       - o.mesh.positions[:, i].min()), 4) for i in range(3)]
    return h, ext, o


S, C = "1 Scene & Objects", "2 Camera"
h, ext, _ = built("box", size=(2, 3, 4))
h2, ext2, _ = built("cube", size=2)
row(S, "Primitive objects", "box and cube", "EasyScene.add box/cube",
    "test_wave26_box_and_cube", {"box_extent": ext, "cube_extent": ext2},
    ext == [2, 3, 4] and ext2 == [2, 2, 2])
h, ext, _ = built("cylinder", radius=1, height=3)
h2, ext2, cone = built("cone", radius=1, height=3)
top = cone.mesh.positions[cone.mesh.positions[:, 2] > 2.9]
row(S, "Primitive objects", "cylinder and cone", "EasyScene.add",
    "test_wave26_cylinder_and_cone",
    {"cyl_extent": ext, "cone_extent": ext2,
     "cone_top_max_x": round(float(abs(top[:, 0]).max()), 4)},
    ext == [2, 2, 3] and float(abs(top[:, 0]).max()) < 0.2)
exts = [built(s, radius=1.5)[1] for s in ("sphere", "ball")]
row(S, "Primitive objects", "sphere and ball", "EasyScene.add",
    "test_wave26_sphere_and_ball", {"extents": exts},
    all(all(abs(e - 3) < 1e-3 for e in x) for x in exts))

sc = EasyScene(ground=None)
h = sc.add("box", size=(1, 1, 1), scale=(2, 3, 4))
scene, _ = sc.build()
diag = [float(scene.objects[0].transform[i][i]) for i in range(3)]
row(S, "Transforms", "scale xyz", "EasyScene.add(scale=(x,y,z))",
    "test_wave26_scale_xyz", {"height": h, "transform_diag": diag},
    diag == [2, 3, 4] and h == 4)

sc = EasyScene(ground=None).box(size=(2, 2, 2), at=(-3, 0, 0))
sc.sphere(radius=1, at=(3, 1, 0))
rep = sc.bounds_report()
row(S, "Describe / inspect scene", "bounds report",
    "EasyScene.bounds_report", "test_wave26_bounds_report",
    {"bounds": rep["bounds"], "per_object": len(rep["per_object"])},
    rep["size"] == [8, 3, 2])

for name, kw, key in [("ground color", dict(color="terracotta"), "color"),
                      ("ground material",
                       dict(color="stone", material="glossy"), "roughness")]:
    sc = EasyScene()
    sc.ground(**kw)
    scene, _ = sc.build()
    val = getattr(scene.objects[0].material, key)
    row(S, "Ground & environment object", name, "EasyScene.ground",
        "test_wave26_" + name.replace(" ", "_"),
        {"describe": {k: sc.describe()[k] for k in
                      ("ground_color", "ground_material")}, key: val},
        val == ("#bc552c" if key == "color" else 0.15))

sc = EasyScene().infinite_ground("sand")
scene, _ = sc.build()
ext = float(scene.objects[0].mesh.positions[:, 0].max()
            - scene.objects[0].mesh.positions[:, 0].min())
row(S, "Ground & environment object", "infinite ground horizon",
    "EasyScene.infinite_ground/ground(infinite=True)",
    "test_wave26_infinite_ground_horizon",
    {"ground_size": sc.describe()["ground_size"],
     "horizon_distance": sc.describe()["horizon_distance"],
     "built_extent_x": ext},
    ext == 2000 and sc.describe()["ground_infinite"])

for name in ("map_short", "film_shot", "product", "city"):
    info = describe_example(name)
    row(S, "Examples / starter scenes", f"{name} example",
        f"examples_easy.example_scene({name!r})",
        f"test_wave26_{name}_example",
        {"objects": info["objects"], "mesh_parts": info["mesh_parts"],
         "camera": info["camera"], "lighting": info["lighting"],
         "render": info["render"]}, info["objects"] > 0)
text = example_spec_json("city")
loaded = load_example_spec_json(text)
row(S, "Examples / starter scenes", "example spec JSON",
    "example_spec_json/load_example_spec_json",
    "test_wave26_example_spec_json",
    {"json_bytes": len(text),
     "loaded_objects": loaded.describe()["objects"]},
    loaded.describe()["objects"] == describe_example("city")["objects"])
report = check_examples()
row(S, "Examples / starter scenes", "check all examples",
    "examples_easy.check_examples", "test_wave26_check_all_examples",
    {"ok": report["ok"],
     "objects": {k: v["objects"] for k, v in report["examples"].items()}},
    report["ok"])

cam = make_camera("hero", target=(1, 2, 3))
row(C, "Camera creation", "look-at target", "make_camera(target=)",
    "test_wave26_look_at_target", {"target": list(cam.target)},
    tuple(cam.target) == (1, 2, 3))
cam = make_camera("top", eye=(4, -7, 3), target=(0, 0, 0.5))
row(C, "Camera creation", "custom eye override", "make_camera(eye=)",
    "test_wave26_custom_eye_override", {"eye": list(cam.eye)},
    tuple(cam.eye) == (4, -7, 3))
pose = EasyScene().camera_pose()
row(C, "Camera creation", "default hero view", "EasyScene.camera_pose",
    "test_wave26_default_hero_view", pose,
    pose["view"] == "hero" and pose["fov"] == 40)
cam = make_camera("hero", distance=9)
row(C, "View presets", "hero view", "VIEW_PRESETS['hero']",
    "test_wave26_hero_view",
    {"eye": [round(v, 3) for v in cam.eye], "fov": cam.fov},
    abs(math.dist(cam.eye, cam.target) - 9) < 1e-6)
eyes = {n: [round(v, 3) for v in make_camera(n).eye] for n in VIEW_PRESETS}
row(C, "View presets", "camera views differ", "make_camera per preset",
    "test_wave26_camera_views_differ", {"views": eyes},
    len({tuple(v) for v in eyes.values()}) == len(eyes))
cam = make_camera("portrait_map", target=(0, 0, 0), distance=10)
row(C, "View presets", "portrait map view",
    "VIEW_PRESETS['portrait'] alias portrait_map",
    "test_wave26_portrait_map_view",
    {"eye": [round(v, 3) for v in cam.eye], "fov": cam.fov,
     "aspect": VIEW_PRESETS["portrait"]["aspect"]},
    cam.eye[0] == 0 and cam.eye[2] > 9)
cam = make_camera("low_dramatic_wide", target=(0, 0, 0.7), distance=9)
hero = make_camera("hero", target=(0, 0, 0.7), distance=9)
row(C, "View presets", "low dramatic wide",
    "VIEW_PRESETS['dramatic'] alias low_dramatic_wide",
    "test_wave26_low_dramatic_wide",
    {"eye": [round(v, 3) for v in cam.eye], "fov": cam.fov,
     "hero_eye_z": round(hero.eye[2], 3)},
    cam.fov == 55 and cam.eye[2] < hero.eye[2])

path = orbit((0, 0, 1), radius=10, azimuth=(0, 90), elevation=0,
             duration=4, easing="linear")
row(C, "Camera animation paths", "orbit path", "animation.orbit",
    "test_wave26_orbit_path",
    {"eye_t0": [round(v, 3) for v in path.sample(0).eye],
     "eye_t4": [round(v, 3) for v in path.sample(4).eye]},
    abs(path.sample(0).eye[0] - 10) < 1e-6
    and abs(path.sample(4).eye[1] - 10) < 1e-6)
path = dolly((0, 0, 1), distance=(12, 6), duration=4, easing="linear",
             fov=40)
dists = [round(path.sample(t).distance, 6) for t in (0, 2, 4)]
row(C, "Camera animation paths", "dolly path", "animation.dolly/DollyPath",
    "test_wave26_dolly_path", {"distances": dists, "fov": 40},
    dists == [12, 9, 6])
frames = orbit((0, 0, 1), radius=8, duration=2,
               easing="linear").sample_frames(24)
row(C, "Camera animation paths", "path sample frames",
    "CameraPath.sample_frames", "test_wave26_path_sample_frames",
    {"frames": len(frames), "first": frames[0][:2],
     "last_frame": frames[-1][0]}, len(frames) == 49)

pose = CameraPose((0, -10, 2), (5, 5, 5), 40)
out = LookAtConstraint((0, 0, 1)).apply(pose)
row(C, "Camera constraints", "look-at constraint", "LookAtConstraint",
    "test_wave26_look_at_constraint", {"target": out.target},
    out.target == (0, 0, 1))
out = FollowConstraint((10, 0, 0), offset=(0, -6, 2)).apply(
    CameraPose((0, -10, 2), (0, 0, 1), 40))
row(C, "Camera constraints", "follow constraint", "FollowConstraint",
    "test_wave26_follow_constraint", {"eye": out.eye, "target": out.target},
    out.eye == (10, -6, 2))
half = LookAtConstraint((0, 0, 2), influence=0.5).apply(
    CameraPose((0, -10, 2), (0, 0, 0), 40))
row(C, "Camera constraints", "influence weight",
    "LookAtConstraint(influence=)", "test_wave26_influence_weight",
    {"half_target": half.target}, half.target == (0, 0, 1))
pose = CameraPose((0, -10, 2), (0, 0, 0), 40)
follow = FollowConstraint((10, 0, 0), offset=(0, -6, 2))
look = LookAtConstraint((10, 0, 3))
a = apply_constraints(pose, [follow, look])
b = apply_constraints(pose, [look, follow])
row(C, "Camera constraints", "constraint stack order", "apply_constraints",
    "test_wave26_constraint_stack_order",
    {"follow_then_look": a.target, "look_then_follow": b.target},
    a.target == (10, 0, 3) and b.target == (10, 0, 0))
shot = Shot(camera=orbit((0, 0, 1), radius=9, duration=4, easing="linear"),
            constraints=[LookAtConstraint(lambda t: (t * 2.0, 0.0, 1.0))])
targets = [shot.sample(t).target for t in (0, 2, 4)]
row(C, "Camera constraints", "moving target track",
    "Shot+LookAtConstraint(callable)", "test_wave26_moving_target_track",
    {"targets": targets}, targets == [(0, 0, 1), (4, 0, 1), (8, 0, 1)])
out = LookAtConstraint((1, 0, 0), offset=(0, 0, 1.6)).apply(pose)
row(C, "Camera constraints", "aim offset", "LookAtConstraint(offset=)",
    "test_wave26_aim_offset", {"target": out.target},
    out.target == (1, 0, 1.6))

t = Timeline(fps=24)
t.add_camera("Wide", eye=(6, -9, 4), target=(0, 0, 1), fov=40)
t.add_camera("Close", eye=(2, -3, 1.5), target=(0, 0, 1), fov=32)
t.scene("shot1", seconds=2, name="a")
t.scene("shot2", seconds=2, name="b")
row(C, "Multi-camera / markers bind", "multiple cameras",
    "Timeline.add_camera", "test_wave26_multiple_cameras",
    {"cameras": t.cameras}, sorted(t.cameras) == ["Close", "Wide"])
t.marker("Cut", at_seconds=2)
t.bind_camera("Cut", "Close")
row(C, "Multi-camera / markers bind", "camera switch at marker",
    "Timeline.bind_camera/camera_at", "test_wave26_camera_switch_at_marker",
    {"camera_at_47": t.camera_at(47), "camera_at_48": t.camera_at(48)},
    t.camera_at(47) is None and t.camera_at(48) == "Close")
t.set_active_camera("Close")
row(C, "Multi-camera / markers bind", "active camera select",
    "Timeline.set_active_camera", "test_wave26_active_camera_select",
    {"active": t.active_camera}, t.active_camera == "Close")
t.set_strip_camera("a", "Wide")
t.set_strip_camera("b", "Close")
restored = Timeline.from_dict(t.to_dict())
row(C, "Multi-camera / markers bind", "camera per strip",
    "Timeline.set_strip_camera/Strip.camera",
    "test_wave26_camera_per_strip",
    {"resolve_0": t.resolve_camera(0), "resolve_60": t.resolve_camera(60),
     "restored_b": restored.camera_for_strip("b")},
    t.resolve_camera(0) == "Wide" and restored.resolve_camera(60) == "Close")

assert len(rows) == 34, len(rows)
assert all(r["check"] for r in rows), [r["row"] for r in rows if not r["check"]]

# Contact sheet: diagram panels (not a render), 6 cols.
from PIL import Image, ImageDraw
cols, pw, ph = 6, 260, 150
sheet = Image.new("RGB", (cols * pw, 6 * ph), (24, 26, 32))
d = ImageDraw.Draw(sheet)
for i, r in enumerate(rows):
    x, y = (i % cols) * pw, (i // cols) * ph
    d.rectangle([x + 4, y + 4, x + pw - 4, y + ph - 4],
                outline=(90, 200, 140), width=2)
    d.text((x + 12, y + 10), f"{i + 1}. {r['row']}"[:38], fill=(240, 240, 240))
    d.text((x + 12, y + 30), r["parent"][:38], fill=(160, 180, 200))
    m = json.dumps(r["metrics"], default=str)
    for j in range(5):
        d.text((x + 12, y + 52 + j * 16), m[j * 38:(j + 1) * 38],
               fill=(200, 210, 190))
    d.text((x + 12, y + ph - 24), "OK", fill=(90, 220, 140))
out_dir = Path(__file__).resolve().parent / "proof"
out_dir.mkdir(exist_ok=True)
sheet.save(out_dir / "wave26_scene_camera_contact.png")
doc = {"wave": 26, "area": "1 Scene & Objects + 2 Camera",
       "baseline_breadth": 874, "advanced": "104/120",
       "reconstructed_pass_areas_1_2": "86/120",
       "reconstruction": "checklist PASS 29 + wave20 12 + wave21 16 + "
                         "wave22 3 + wave23 scene-camera 12 + wave25 "
                         "scene 6 + shot framing 6 + cheat_sheet "
                         "vocabulary/preview counts bounds plan 2 = 86",
       "candidate_rows": 34, "rows": rows, "checks_all_true": True,
       "contact_sheet": "proof/wave26_scene_camera_contact.png",
       "seconds": round(time.time() - t0, 3), "heavy_render": False,
       "speed_note": "easy-API dict/math ops, no Ashen-main equivalent "
                     "to ratio against; no op measured slower than main "
                     "in this area (material construct 0.959x wave25, "
                     "other area, unchanged)"}
(out_dir / "wave26_scene_camera.json").write_text(
    json.dumps(doc, indent=1, default=str))
print(f"wave26 scene+camera: 34/34 checks, {doc['seconds']}s, "
      f"proof/wave26_scene_camera.json + contact png")
