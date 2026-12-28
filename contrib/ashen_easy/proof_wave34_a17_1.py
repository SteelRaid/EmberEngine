"""Wave34 A17-1 retry: FBX + USD legs of the Blender asset.

Same CC0 Blender scene as wave30 (proof/wave30_a17_1_source.blend,
truth proof/wave30_a17_1_source.json), exported by real Blender 5.3
(proof_wave34_a17_1_blender.py) to proof/wave34_a17_1_asset.fbx /
.usda / .usdc.  Each leg is loaded through the generic loader
(FBX native fbx_io, USDA native usd_abc, USDC via real pxr) and
measured against the Blender source truth: geometry bounds, camera,
lights, materials/texture, skin (parents/inverse-bind/weights),
animation channels, and posed vertices at 5 frames.  Renders posed
panels through each leg's own imported camera.

Before this wave (measured on these exports): FBX cameras=0,
joint parents all None, inverse_bind=[], anim target_joint=None,
metallic=0, emissive white, pose NN RMS 0.263 m at t=1s; USDA
cameras/skins/animations empty, UVs padded (time-sampled
primvars:st:indices unread); pxr USDC bounds mirrored (world matrix
transposed), camera position (0,0,0), 1 material (GeomSubset
ignored), no skin/animation.

Run: python3 proof_wave34_a17_1.py
Writes proof/wave34_a17_1.json + .png (1280x720).  Candidate only:
not confirmed until adjudicated.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import formats as F  # noqa: E402

PROOF = HERE / "proof"
TRUTH = json.loads((PROOF / "wave30_a17_1_source.json").read_text())
LEGS = [("fbx", PROOF / "wave34_a17_1_asset.fbx"),
        ("usda", PROOF / "wave34_a17_1_asset.usda"),
        ("usdc_pxr", PROOF / "wave34_a17_1_asset.usdc")]


def to_yup(v):
    return (v[0], v[2], -v[1])


def nn(a, b):
    d = np.empty(len(a))
    for i in range(0, len(a), 512):
        d[i:i + 512] = np.linalg.norm(
            a[i:i + 512, None, :] - b[None, :, :], axis=2).min(axis=1)
    return {"rms_m": float(np.sqrt((d ** 2).mean())),
            "max_m": float(d.max())}


def leg_metrics(name, path):
    model = F.load_model(path)
    src_cam = TRUTH["camera"]
    cam = model.cameras[0]
    fwd = np.array(cam["forward"], dtype=float)
    fwd /= np.linalg.norm(fwd)
    src_fwd = np.array(to_yup(src_cam["forward"]))
    angle = math.degrees(math.acos(max(-1.0, min(
        1.0, float(fwd @ src_fwd)))))
    mats = {}
    for mat in model.materials:
        src = TRUTH["materials"][mat["name"]]
        textured = bool(mat.get("base_color_texture"))
        mats[mat["name"]] = {
            "base_color_err": None if textured and name != "fbx" else
                max(abs(a - b) for a, b in
                    zip(mat["base_color"], src["base_color"])),
            "metallic_err": abs(mat["metallic"] - src["metallic"]),
            "roughness_err": abs(mat["roughness"] - src["roughness"]),
            "emissive_err": max(abs(a - b * src["emission_strength"])
                                for a, b in zip(
                                    mat["emissive"],
                                    src["emission_color"][:3])),
            "texture": mat.get("base_color_texture"),
        }
    skin = model.skins[0]
    # USD joint names sanitize ".L" -> "_L"
    joints_norm = [j.replace("_L", ".L").replace("_R", ".R")
                   for j in skin["joints"]]
    parents = {skin["joints"][i]: (skin["joints"][jn["parent"]]
                                   if jn["parent"] is not None else None)
               for i, jn in enumerate(skin["joint_nodes"])}
    parents_norm = {k.replace("_L", ".L").replace("_R", ".R"):
                    (v.replace("_L", ".L").replace("_R", ".R")
                     if v else None) for k, v in parents.items()}
    truth_parents = {k: v["parent"] for k, v in TRUTH["bones"].items()}
    anim = model.animations[0]
    joint_channels = [c for c in anim["channels"]
                      if c.get("target_joint") is not None]
    poses, posed = {}, {}
    for frame in TRUTH["frames"]:
        t = (frame - 1) / TRUTH["fps"]
        verts = np.array(F.evaluate_pose(model, t))
        posed[t] = verts
        truth_v = np.array([to_yup(v) for v in
                            TRUTH["evaluated"][str(frame)]["vertices"]])
        poses[f"frame{frame}_t{t:.1f}s"] = {
            "truth_to_posed": nn(truth_v, verts),
            "posed_to_truth": nn(verts, truth_v)}
    bounds = model.bounds()
    metrics = {
        "asset": path.name,
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "vertices": model.vertex_count, "faces": model.face_count,
        "bounds": [list(bounds[0]), list(bounds[1])],
        "bounds_err_m": max(
            abs(bounds[0][0] + 0.87), abs(bounds[0][1]),
            abs(bounds[0][2] + 0.35), abs(bounds[1][0] - 0.87),
            abs(bounds[1][1] - 2.015), abs(bounds[1][2] - 0.23)),
        "uvs": len(model.uvs), "normals": len(model.normals),
        "camera": {
            "name": cam["name"],
            "position_err_m": float(np.linalg.norm(
                np.array(cam["position"])
                - np.array(to_yup(src_cam["location"])))),
            "forward_angle_err_deg": angle,
            "yfov_err_rad": abs(cam["yfov"] - src_cam["angle_y_rad"]),
            "aspect": cam["aspect"],
            "znear_err_m": abs(cam["znear"] - src_cam["clip_start"]),
            "zfar_err_m": abs(cam["zfar"] - src_cam["clip_end"])},
        "lights": [{"name": li["name"], "type": li["type"],
                    "color": li["color"],
                    "position": list(li["position"]),
                    "intensity_raw": li["intensity"]}
                   for li in model.lights],
        "materials": mats,
        "face_material_counts": {
            model.materials[i]["name"]: model.face_materials.count(i)
            for i in sorted(set(model.face_materials))},
        "skin": {
            "joints": skin["joints"],
            "joint_names_match_source":
                sorted(joints_norm) == sorted(TRUTH["bones"]),
            "parents_match_source": parents_norm == truth_parents,
            "inverse_bind_matrices": len(
                skin["inverse_bind_matrices"]),
            "weight_sum_max_err": max(
                abs(sum(w) - 1.0) for w in model.joint_weights),
            "multi_weight_fraction": sum(
                1 for w in model.joint_weights
                if sum(1 for x in w if x > 0.001) > 1)
                / model.vertex_count},
        "animation": {
            "name": anim["name"], "channels": len(anim["channels"]),
            "joint_channels": len(joint_channels),
            "target_joints": sorted({c["target_joint"]
                                     for c in joint_channels}),
            "time_range_s": [min(min(c["times"])
                                 for c in joint_channels),
                             max(max(c["times"])
                                 for c in joint_channels)]},
        "poses": poses,
        "worst_pose_rms_m": max(
            v[s]["rms_m"] for v in poses.values() for s in v),
        "worst_pose_max_m": max(
            v[s]["max_m"] for v in poses.values() for s in v),
    }
    return model, metrics, posed


def render_panel(img, box, model, verts, label):
    cam = model.cameras[0]
    wm = cam["world_matrix"]
    right = np.array([wm[0], wm[4], wm[8]])
    up = np.array([wm[1], wm[5], wm[9]])
    fwd = np.array(cam["forward"], dtype=float)
    fwd /= np.linalg.norm(fwd)
    sun = next(li for li in model.lights
               if li["type"] == "directional")
    light_dir = -np.array(sun["direction"], dtype=float)
    light_dir /= np.linalg.norm(light_dir)
    tan_half = math.tan(cam["yfov"] / 2)
    x0, y0, x1, y1 = box
    rel = verts - np.array(cam["position"])
    depth = rel @ fwd
    px = x0 + ((rel @ right) / (depth * tan_half * cam["aspect"])
               * 0.5 + 0.5) * (x1 - x0)
    py = y0 + (0.5 - (rel @ up) / (depth * tan_half) * 0.5) * (y1 - y0)
    pts = np.stack([px, py], axis=1)
    faces = np.array(model.faces)
    tri = verts[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nl = np.linalg.norm(normals, axis=1)
    nl[nl == 0] = 1.0
    shade = 0.32 + 0.68 * np.abs((normals / nl[:, None]) @ light_dir)
    # texture sidecar resolved relative to the asset in proof/
    tex_px = tex_size = None
    for mat in model.materials:
        if mat.get("base_color_texture"):
            tp = (PROOF / mat["base_color_texture"]).resolve()
            if tp.exists():
                tex = Image.open(tp).convert("RGB")
                tex_px, tex_size = tex.load(), tex.size
    uvs = np.array(model.uvs) if model.uvs else None
    d = ImageDraw.Draw(img)
    d.rectangle(box, fill=(22, 26, 36))
    order = np.argsort(-depth[faces].mean(axis=1))
    for fi in order:
        if depth[faces[fi]].min() <= cam["znear"]:
            continue
        mi = model.face_materials[fi]
        mat = model.materials[mi] if mi is not None else None
        if tex_px and mat and mat.get("base_color_texture") \
                and uvs is not None:
            uv = uvs[faces[fi]].mean(axis=0)
            base = np.array(tex_px[int((uv[0] % 1) * (tex_size[0] - 1)),
                                   int(((1 - uv[1]) % 1)
                                       * (tex_size[1] - 1))][:3]) / 255
            # USD textured material carries no diffuse factor (white);
            # FBX carries it -- multiply so panels are comparable
            if mat["base_color"][:3] != [1, 1, 1]:
                base = base * np.array(mat["base_color"][:3]) ** (1 / 2.2)
        elif mat:
            base = np.power(np.clip(mat["base_color"][:3], 0, 1), 1 / 2.2)
        else:
            base = np.array([0.7, 0.7, 0.7])
        emissive = np.array(mat["emissive"]) * 0.55 if mat else 0
        col = tuple(int(255 * c) for c in
                    np.clip(base * shade[fi] + emissive, 0, 1))
        d.polygon([tuple(pts[i]) for i in faces[fi]], fill=col)
    d.text((x0 + 4, y0 - 16), label, fill=(235, 235, 235))
    crop = img.crop(box).convert("RGB")
    return sum(1 for p in crop.getdata() if p != (22, 26, 36))


def main():
    legs, models, posed_all = {}, {}, {}
    for name, path in LEGS:
        model, metrics, posed = leg_metrics(name, path)
        legs[name], models[name], posed_all[name] = metrics, model, posed
        print(name, "verts", metrics["vertices"],
              "worst_pose_rms_m", metrics["worst_pose_rms_m"],
              "cam_pos_err", metrics["camera"]["position_err_m"])
    img = Image.new("RGB", (1280, 720), (14, 16, 22))
    specs = [("fbx", 0.0), ("fbx", 1.0), ("usda", 1.0), ("usdc_pxr", 2.0)]
    panels = []
    for idx, (leg, t) in enumerate(specs):
        col, row = idx % 2, idx // 2
        box = (col * 640 + 4, row * 360 + 24,
               (col + 1) * 640 - 4, (row + 1) * 360 - 4)
        label = f"{leg} t={t:.1f}s through imported HeroCamera"
        n = render_panel(img, box, models[leg], posed_all[leg][t], label)
        panels.append({"label": label, "nonbg_px": n})
    assert all(p["nonbg_px"] > 3000 for p in panels), panels
    for name, m in legs.items():
        assert m["faces"] == 7700, (name, m["faces"])
        assert m["camera"]["position_err_m"] < 1e-4, name
        assert m["camera"]["forward_angle_err_deg"] < 0.01, name
        assert m["camera"]["yfov_err_rad"] < 1e-5, name
        assert m["skin"]["joint_names_match_source"], name
        assert m["skin"]["parents_match_source"], name
        assert m["skin"]["inverse_bind_matrices"] == 17, name
        assert m["animation"]["joint_channels"] >= 51, name
        tr = m["animation"]["time_range_s"]
        assert abs(tr[0]) < 1e-9 and abs(tr[1] - 2.0) < 1e-9, (name, tr)
        assert m["worst_pose_rms_m"] < 5e-6, (name, m["worst_pose_rms_m"])
        assert m["worst_pose_max_m"] < 1e-5, (name, m["worst_pose_max_m"])
        for mat_name, row in m["materials"].items():
            assert row["metallic_err"] < 1e-5, (name, mat_name, row)
            assert row["roughness_err"] < 1e-5, (name, mat_name, row)
            assert row["emissive_err"] < 1e-4, (name, mat_name, row)
            if row["base_color_err"] is not None:
                assert row["base_color_err"] < 1e-5, (name, mat_name, row)
    result = {
        "wave": 34, "sub": "A17-1",
        "verdict": "candidate (not confirmed)",
        "bar": "FBX+USD legs of one Blender asset carrying "
               "animation+camera+materials+skin, per-leg fidelity "
               "vs Blender source truth",
        "before": {
            "fbx": "cameras=0 lights=0, joint parents all None, "
                   "inverse_bind=[], anim target_joint=None, "
                   "metallic=0, emissive white, pose NN RMS "
                   "0.263 m at t=1s (bind exact)",
            "usda": "cameras/skins/animations empty, UVs padded "
                    "(time-sampled primvars:st:indices unread), "
                    "rotateXYZ multi-axis transposed",
            "usdc_pxr": "bounds mirrored (world matrix transposed), "
                        "camera position (0,0,0), 1 material "
                        "(GeomSubset ignored), no skin/animation"},
        "fixes": [
            "fbx_io: camera/light extraction (+X-forward -> -Z), "
            "material metallic/roughness/emissive/texture "
            "connections, root-joint ancestor folding + inverse "
            "bind from Cluster TransformLink, anim target_joint + "
            "take LocalStart offset",
            "usd_abc: scene_extras cameras/lights/UsdSkel, "
            "primvars:skel joint data, time-sampled :indices, "
            "rotateXYZ order Rz*Ry*Rx, property metadata "
            "(elementSize)",
            "formats: USD merge joint data + extras, pxr world "
            "matrix transpose, GeomSubset materials, primvar "
            "indices, UsdSkel via pxr, USDZ-USDC via pxr"],
        "legs": legs,
        "render": {"proof_png": "wave34_a17_1.png",
                   "size": [1280, 720], "panels": panels},
        "limits": [
            "USD ArmourSteel base_color is white: Blender USD "
            "exports diffuseColor connected to the texture with no "
            "factor in the file (FBX leg carries the factor); "
            "metallic/roughness/emissive exact on all legs",
            "light intensity units differ per format (FBX 100x "
            "Blender watts, USD scaled); colour/type/position/"
            "direction measured",
            "USD joint names sanitize .L/.R to _L/_R; USDA/USDC "
            "vertices corner-expanded (23100) by faceVarying "
            "normals/UVs",
            "USDC requires real pxr (usd-core); native USDA leg "
            "needs no library. Autodesk FBX SDK not installed -- "
            "FBX verified vs Blender export + assimp, not the SDK",
            "render is the painter path through each imported "
            "camera, not a Cycles reference; fidelity is measured "
            "on data, pixels are the visual check"],
    }
    img.save(PROOF / "wave34_a17_1.png")
    (PROOF / "wave34_a17_1.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({"panels": panels,
                      "worst_rms": {k: v["worst_pose_rms_m"]
                                    for k, v in legs.items()}},
                     indent=1))
    print("wrote", PROOF / "wave34_a17_1.png",
          PROOF / "wave34_a17_1.json")


if __name__ == "__main__":
    main()
