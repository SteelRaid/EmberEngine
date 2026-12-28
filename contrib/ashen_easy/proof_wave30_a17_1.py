"""Wave30 A17-1 fix: ONE genuinely Blender-exported asset, all legs.

The wave29 adjudication rejected A17-1 as a composite of unrelated
files (CesiumMan generator=COLLADA2GLTF, FBX/USD legs without fidelity
metrics). This proof uses a single asset authored and exported by real
Blender 5.3.0 (proof_wave30_a17_1_blender.py; .blend source shipped in
proof/), carrying animation + camera + materials/texture + skin in one
.glb, loaded through the generic formats.load_model path and rendered
through its own imported camera. Every leg is measured against the
pre-export Blender source truth (proof/wave30_a17_1_source.json:
evaluated skinned vertices per frame, camera, Principled values).

Run: python3 proof_wave30_a17_1.py
Writes proof/wave30_a17_1.json + proof/wave30_a17_1.png (1280x720).
"""
import hashlib
import io
import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import formats as F  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
ASSET = PROOF / "wave30_a17_1_asset.glb"
BLEND = PROOF / "wave30_a17_1_source.blend"
TRUTH = json.loads((PROOF / "wave30_a17_1_source.json").read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def to_gltf(p):
    """Blender Z-up (x,y,z) -> glTF Y-up (x,z,-y), the exporter's map."""
    return (p[0], p[2], -p[1])


def nn_stats(a, b):
    """Nearest-neighbour distance stats both ways (vertex order/split
    differs after export, so sets are compared, not indices)."""
    out = {}
    for label, src, dst in (("src_to_loader", a, b), ("loader_to_src", b, a)):
        d = np.empty(len(src))
        for i in range(0, len(src), 512):
            chunk = src[i:i + 512]
            dist = np.linalg.norm(chunk[:, None, :] - dst[None, :, :], axis=2)
            d[i:i + 512] = dist.min(axis=1)
        out[label] = {"rms_m": float(np.sqrt((d ** 2).mean())),
                      "p95_m": float(np.percentile(d, 95)),
                      "max_m": float(d.max())}
    return out


def main():
    checks = {}
    # ---- provenance: one file, Blender generator, licence, sha256 ----
    raw = ASSET.read_bytes()
    glb_json = json.loads(raw[20:20 + struct.unpack("<I", raw[12:16])[0]])
    checks["provenance"] = {
        "asset": ASSET.name, "bytes": len(raw), "sha256": sha256(ASSET),
        "generator": glb_json["asset"]["generator"],
        "blender_version": TRUTH["blender_version"],
        "licence": TRUTH["licence"],
        "source_blend": BLEND.name, "source_blend_bytes": BLEND.stat().st_size,
        "source_blend_sha256": sha256(BLEND),
        "authoring_script": "proof_wave30_a17_1_blender.py",
        "why_authored": "no existing single file carries all four legs: "
                        "CesiumMan generator=COLLADA2GLTF, Knight.glb "
                        "(Blender I/O v1.7.33) has 0 cameras, Fox has "
                        "no camera (wave29 adjudication A17-1)",
        "glb_chunk_counts": {
            "cameras": len(glb_json.get("cameras", [])),
            "skins": len(glb_json.get("skins", [])),
            "animations": len(glb_json.get("animations", [])),
            "materials": len(glb_json.get("materials", [])),
            "images": len(glb_json.get("images", [])),
            "nodes": len(glb_json.get("nodes", [])),
            "extensions_used": glb_json.get("extensionsUsed", []),
        },
    }
    assert "Blender" in checks["provenance"]["generator"]

    model = F.load_model(ASSET)   # generic loader, no special-casing
    assert model.cameras and model.skins and model.animations
    assert len(model.materials) >= 4 and model.images

    # ---- geometry leg ----
    rest_truth = np.array([to_gltf(v) for v in
                           TRUTH["evaluated"]["1"]["vertices"]])
    loader_rest = np.array(model.vertices)
    checks["geometry"] = {
        "loader_vertices": model.vertex_count,
        "source_vertices": TRUTH["evaluated"]["1"]["vertex_count"],
        "note": "exporter splits vertices at UV/material seams",
        "loader_faces": model.face_count,
        "source_triangles": TRUTH["evaluated"]["1"]["triangle_count"],
        "bounds_loader": model.bounds(),
        "bounds_source_gltf": [rest_truth.min(axis=0).tolist(),
                               rest_truth.max(axis=0).tolist()],
        "bounds_max_err_m": float(np.abs(
            np.array(model.bounds()) -
            np.array([rest_truth.min(axis=0),
                      rest_truth.max(axis=0)])).max()),
        "rest_vertex_set_nn": nn_stats(rest_truth, loader_rest),
    }

    # ---- camera leg (vs Blender source, converted) ----
    cam = model.cameras[0]
    wm = cam["world_matrix"]            # row-major; columns are basis
    right = np.array([wm[0], wm[4], wm[8]])
    up = np.array([wm[1], wm[5], wm[9]])
    back = np.array([wm[2], wm[6], wm[10]])
    fwd = -back / np.linalg.norm(back)
    src_pos = np.array(to_gltf(TRUTH["camera"]["location"]))
    src_fwd = np.array(to_gltf(TRUTH["camera"]["forward"]))
    src_fwd /= np.linalg.norm(src_fwd)
    angle_err = math.degrees(math.acos(
        max(-1.0, min(1.0, float(fwd @ src_fwd)))))
    checks["camera"] = {
        "name": cam["name"], "type": cam["type"],
        "loader_position": list(cam["position"]),
        "source_position_gltf": src_pos.tolist(),
        "position_err_m": float(np.linalg.norm(
            np.array(cam["position"]) - src_pos)),
        "forward_loader": fwd.tolist(),
        "forward_source_gltf": src_fwd.tolist(),
        "forward_angle_err_deg": angle_err,
        "yfov_loader_rad": cam["yfov"],
        "yfov_source_angle_y_rad": TRUTH["camera"]["angle_y_rad"],
        "yfov_err_rad": abs(cam["yfov"] - TRUTH["camera"]["angle_y_rad"]),
        "aspect_loader": cam["aspect"],
        "znear_err_m": abs(cam["znear"] - TRUTH["camera"]["clip_start"]),
        "zfar_err_m": abs(cam["zfar"] - TRUTH["camera"]["clip_end"]),
        "lens_mm_source": TRUTH["camera"]["lens_mm"],
    }

    # ---- lights leg (bonus, same file) ----
    checks["lights"] = [{
        "name": li["name"], "type": li["type"], "color": li["color"],
        "color_err_vs_source": max(
            abs(a - b) for a, b in zip(
                li["color"],
                next(s["color"] for s in TRUTH["lights"]
                     if s["name"] == li["name"]))),
        "intensity_loader": li["intensity"],
        "energy_source_blender": next(
            s["energy"] for s in TRUTH["lights"] if s["name"] == li["name"]),
        "note": "glTF punctual intensity is candela/lux-scaled by the "
                "exporter, not Blender watts; colour/type/presence are "
                "the fidelity claim",
    } for li in model.lights]

    # ---- materials + texture leg ----
    mat_rows = {}
    for mat in model.materials:
        src = TRUTH["materials"][mat["name"]]
        emissive_loader = [c * mat.get("emissive_strength", 1.0)
                           for c in mat["emissive"]]
        emissive_src = [c * src["emission_strength"]
                        for c in src["emission_color"][:3]]
        mat_rows[mat["name"]] = {
            "base_color_loader": mat["base_color"],
            "base_color_source": src["base_color"],
            "base_color_err": (None if src["has_texture"] else max(
                abs(a - b) for a, b in zip(mat["base_color"],
                                           src["base_color"]))),
            "base_color_note": ("textured: exporter writes factor white, "
                                "colour lives in the texture (measured "
                                "below)") if src["has_texture"] else "",
            "metallic_err": abs(mat["metallic"] - src["metallic"]),
            "roughness_err": abs(mat["roughness"] - src["roughness"]),
            "emissive_x_strength_loader": emissive_loader,
            "emissive_x_strength_source": emissive_src,
            "emissive_err": max(abs(a - b) for a, b in
                                zip(emissive_loader, emissive_src)),
            "double_sided_loader": mat["double_sided"],
            "double_sided_source": src["double_sided"],
            "has_base_color_texture": mat["has_base_color_texture"],
            "faces": sum(1 for fm in model.face_materials
                         if fm == model.materials.index(mat)),
        }
    tex = Image.open(io.BytesIO(model.images[0]["data"])).convert("RGB")
    tex_src = Image.open(PROOF / TRUTH["texture"]["source_png"]).convert("RGB")
    tex_diff = np.abs(np.array(tex, dtype=float) -
                      np.array(tex_src, dtype=float))
    checks["materials"] = mat_rows
    checks["texture"] = {
        "name": model.images[0]["name"], "mime": model.images[0]["mime"],
        "loader_size": list(tex.size), "source_size": TRUTH["texture"]["size"],
        "mean_abs_pixel_diff_vs_source_png": float(tex_diff.mean()),
        "max_abs_pixel_diff": float(tex_diff.max()),
        "unique_colours": len(set(tex.getdata())),
    }

    # ---- skin leg ----
    weights = np.array(model.joint_weights)
    influences = (weights > 0.001).sum(axis=1)
    checks["skin"] = {
        "joints_loader": model.skins[0]["joints"],
        "joints_source": list(TRUTH["bones"].keys()),
        "joint_names_match_source": (
            sorted(model.skins[0]["joints"]) ==
            sorted(TRUTH["bones"].keys())),
        "joint_count": len(model.skins[0]["joints"]),
        "inverse_bind_matrices": len(
            model.skins[0]["inverse_bind_matrices"]),
        "weight_sum_max_err": float(np.abs(weights.sum(axis=1) - 1).max()),
        "verts_multi_influence_frac": float((influences > 1).mean()),
        "max_influences_per_vert": int(influences.max()),
        "mean_influences_per_vert": float(influences.mean()),
    }

    # ---- animation leg + skinned-pose fidelity vs Blender evaluated ----
    anim = model.animations[0]
    checks["animation"] = {
        "name": anim["name"], "name_source": TRUTH["action"],
        "channels": len(anim["channels"]),
        "channels_by_path": dict(Counter(c["path"]
                                         for c in anim["channels"])),
        "duration_s": max(max(c["times"]) for c in anim["channels"]),
        "source_duration_s": (49 - 1) / TRUTH["fps"],
        "target_joints_animated": len({c["target_name"]
                                       for c in anim["channels"]}),
    }
    pose_rows = {}
    posed = {}
    for frame in TRUTH["frames"]:
        t = (frame - 1) / TRUTH["fps"]
        truth_v = np.array([to_gltf(v) for v in
                            TRUTH["evaluated"][str(frame)]["vertices"]])
        loader_v = np.array(F.evaluate_pose(model, t))
        posed[t] = loader_v
        pose_rows[f"t={t:.1f}s_frame{frame}"] = nn_stats(truth_v, loader_v)
    checks["skin_animation_pose_fidelity"] = pose_rows
    # displacement magnitude: truth exact per-vertex, loader per-vertex
    truth_disp = np.linalg.norm(
        np.array([to_gltf(v) for v in TRUTH["evaluated"]["25"]["vertices"]])
        - np.array([to_gltf(v) for v in
                    TRUTH["evaluated"]["1"]["vertices"]]), axis=1)
    loader_disp = np.linalg.norm(posed[1.0] - posed[0.0], axis=1)
    checks["pose_delta_t0_to_t1"] = {
        "source_mean_m": float(truth_disp.mean()),
        "loader_mean_m": float(loader_disp.mean()),
        "source_max_m": float(truth_disp.max()),
        "loader_max_m": float(loader_disp.max()),
        "mean_err_m": abs(float(truth_disp.mean() - loader_disp.mean())),
    }

    # ---- render through the imported camera (perspective painter) ----
    sun = next(li for li in model.lights if li["type"] == "directional")
    swm = sun["world_matrix"]
    light_dir = -np.array([swm[2], swm[6], swm[10]])
    light_dir /= np.linalg.norm(light_dir)
    tan_half = math.tan(cam["yfov"] / 2)

    def project(points, box):
        x0, y0, x1, y1 = box
        rel = points - np.array(cam["position"])
        cx, cy = rel @ right, rel @ up
        depth = rel @ fwd
        ndc_x = cx / (depth * tan_half * cam["aspect"])
        ndc_y = cy / (depth * tan_half)
        px = x0 + (ndc_x * 0.5 + 0.5) * (x1 - x0)
        py = y0 + (0.5 - ndc_y * 0.5) * (y1 - y0)
        return np.stack([px, py], axis=1), depth

    # projected-centroid fidelity: source verts vs loader verts, same cam
    box = (0, 0, 640, 360)
    proj_rows = {}
    for frame in (1, 25, 49):
        t = (frame - 1) / TRUTH["fps"]
        truth_v = np.array([to_gltf(v) for v in
                            TRUTH["evaluated"][str(frame)]["vertices"]])
        p_src, _ = project(truth_v, box)
        p_ldr, _ = project(posed[t], box)
        proj_rows[f"t={t:.1f}s"] = {
            "centroid_err_px_640x360": float(np.linalg.norm(
                p_src.mean(axis=0) - p_ldr.mean(axis=0))),
            "bbox_max_err_px_640x360": float(np.abs(
                np.array([p_src.min(axis=0), p_src.max(axis=0)]) -
                np.array([p_ldr.min(axis=0), p_ldr.max(axis=0)])).max()),
        }
    checks["camera_projection_fidelity"] = proj_rows
    checks["camera_projection_note"] = (
        "bbox err ~1e-5 px is the camera fidelity metric; centroid "
        "err ~0.8px is vertex-split weighting (exporter duplicates "
        "seam vertices), not camera error")

    tex_px = tex.load()
    faces = np.array(model.faces)
    face_mats = model.face_materials
    uvs = np.array(model.uvs)

    def render_panel(img, box, verts, use_texture=True):
        d = ImageDraw.Draw(img)
        d.rectangle(box, fill=(22, 26, 36))
        # ground grid line at y=0 through camera (context, not in asset)
        pts, depth = project(verts, box)
        tri = verts[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nl = np.linalg.norm(normals, axis=1)
        nl[nl == 0] = 1.0
        normals = normals / nl[:, None]
        shade = 0.32 + 0.68 * np.abs(normals @ light_dir)
        order = np.argsort(-depth[faces].mean(axis=1))
        for fi in order:
            if depth[faces[fi]].min() <= cam["znear"]:
                continue
            mi = face_mats[fi]
            mat = model.materials[mi] if mi is not None else None
            if (use_texture and mat and mat["has_base_color_texture"]):
                uv = uvs[faces[fi]].mean(axis=0)
                base = np.array(tex_px[int((uv[0] % 1) * (tex.width - 1)),
                                       int(((1 - uv[1]) % 1)
                                           * (tex.height - 1))][:3]) / 255
            elif mat:
                base = np.array(mat["base_color"][:3])
                if mat["name"] == "ArmourSteel" and not use_texture:
                    base = np.array([0.55, 0.62, 0.72])
                # linear -> display approx
                base = np.power(np.clip(base, 0, 1), 1 / 2.2)
            else:
                base = np.array([0.7, 0.7, 0.7])
            emissive = np.zeros(3)
            if mat and any(mat["emissive"]):
                emissive = np.array(mat["emissive"]) * \
                    mat.get("emissive_strength", 1.0) * 0.55
            col = tuple(int(255 * c) for c in
                        np.clip(base * shade[fi] + emissive, 0, 1))
            d.polygon([tuple(pts[i]) for i in faces[fi]], fill=col)
        crop = img.crop(box).convert("RGB")
        return sum(1 for p in crop.getdata() if p != (22, 26, 36))

    img = Image.new("RGB", (1280, 720), (14, 16, 22))
    d = ImageDraw.Draw(img)
    panels = []
    specs = [(0, "t=0.0s rest, imported camera", posed[0.0], True),
             (1, "t=1.0s salute, imported camera", posed[1.0], True),
             (2, "t=2.0s arms up, imported camera", posed[2.0], True),
             (3, "t=1.0s texture OFF ablation", posed[1.0], False)]
    for idx, label, verts, use_tex in specs:
        col, row = idx % 2, idx // 2
        box = (col * 640 + 4, row * 360 + 24,
               (col + 1) * 640 - 4, (row + 1) * 360 - 4)
        n = render_panel(img, box, verts, use_texture=use_tex)
        d.text((col * 640 + 8, row * 360 + 6), label,
               fill=(235, 235, 235))
        panels.append({"label": label, "nonbg_px": n})
    assert all(p["nonbg_px"] > 3000 for p in panels), panels
    # ablation diff at panel size
    a = Image.new("RGB", (640, 360), (22, 26, 36))
    b = Image.new("RGB", (640, 360), (22, 26, 36))
    render_panel(a, (0, 0, 640, 360), posed[1.0], use_texture=True)
    render_panel(b, (0, 0, 640, 360), posed[1.0], use_texture=False)
    abl_diff = int((np.abs(np.array(a, dtype=int) -
                           np.array(b, dtype=int)).max(axis=2) > 8).sum())
    checks["render"] = {
        "proof_png": "wave30_a17_1.png", "size": [1280, 720],
        "through": "imported HeroCamera (yfov/aspect/position from file)",
        "light": "imported KeySun direction",
        "panels": panels, "texture_off_ablation_px_diff_gt8": abl_diff,
    }
    assert abl_diff > 1000, abl_diff

    # ---- verdict thresholds (predeclared here, asserted) ----
    worst_pose_rms = max(r[s]["rms_m"] for r in pose_rows.values()
                         for s in r)
    worst_pose_max = max(r[s]["max_m"] for r in pose_rows.values()
                         for s in r)
    checks["thresholds"] = {
        "camera_position_err_m_lt": 1e-4,
        "camera_forward_angle_err_deg_lt": 0.01,
        "yfov_err_rad_lt": 1e-5,
        "material_factor_err_lt": 1e-5,
        "texture_mean_abs_diff_lt": 1.0,
        "weight_sum_max_err_lt": 1e-5,
        "pose_nn_rms_m_lt": 0.005,
        "pose_nn_max_m_lt": 0.02,
        "worst_pose_nn_rms_m": worst_pose_rms,
        "worst_pose_nn_max_m": worst_pose_max,
    }
    assert checks["camera"]["position_err_m"] < 1e-4
    assert checks["camera"]["forward_angle_err_deg"] < 0.01
    assert checks["camera"]["yfov_err_rad"] < 1e-5
    for row in mat_rows.values():
        assert row["metallic_err"] < 1e-5 and row["roughness_err"] < 1e-5
        assert row["emissive_err"] < 1e-4
        if row["base_color_err"] is not None:
            assert row["base_color_err"] < 1e-5
    assert checks["texture"]["mean_abs_pixel_diff_vs_source_png"] < 1.0
    assert checks["skin"]["weight_sum_max_err"] < 1e-5
    assert checks["skin"]["joint_names_match_source"]
    assert worst_pose_rms < 0.005 and worst_pose_max < 0.02, \
        (worst_pose_rms, worst_pose_max)

    result = {
        "wave": 30, "sub": "A17-1",
        "bar": "one Blender-exported glTF/FBX/USD asset carrying "
               "animation+camera+materials+skin, per-leg fidelity "
               "metrics vs source values (wave29 adjudication)",
        "checks": checks,
        "limits": [
            "asset authored in Blender for this proof (CC0), not a "
            "third-party download: no known third-party single file "
            "carries camera+skin+animation+materials together; "
            "provenance is the shipped .blend + authoring script + "
            "generator string, all re-runnable",
            "glTF leg only: FBX/USD legs of A17-1 are not re-proven "
            "here; A17-3 library state unchanged",
            "render is the engine's painter path through the imported "
            "camera, not a Blender Cycles reference render; fidelity "
            "is measured on data (pose/camera/material/texture), "
            "pixels are the visual check",
            "light intensity units differ by design (Blender watts vs "
            "glTF candela/lux); colour/type/direction measured",
        ],
    }
    img.save(PROOF / "wave30_a17_1.png")
    (PROOF / "wave30_a17_1.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({
        "generator": checks["provenance"]["generator"],
        "sha256": checks["provenance"]["sha256"],
        "camera_pos_err_m": checks["camera"]["position_err_m"],
        "camera_fwd_err_deg": checks["camera"]["forward_angle_err_deg"],
        "yfov_err_rad": checks["camera"]["yfov_err_rad"],
        "worst_pose_nn_rms_m": worst_pose_rms,
        "worst_pose_nn_max_m": worst_pose_max,
        "pose_delta": checks["pose_delta_t0_to_t1"],
        "texture_mean_diff":
            checks["texture"]["mean_abs_pixel_diff_vs_source_png"],
        "panels": panels, "ablation_px": abl_diff,
    }, indent=1))
    print("wrote", PROOF / "wave30_a17_1.png", PROOF / "wave30_a17_1.json")


if __name__ == "__main__":
    main()
