"""Wave28 worker K: animation / rigging / object-animation end-to-end proof.

Renders a real short sequence (not diagrams) with a FIXED camera:
  * hero crate driven by object_animation.ObjectAnimation (quaternion
    rotation mode, location/scale/delta_location/custom-property keys),
    sampled per frame -> matrix_basis -> mesh vertices -> pbr_raster;
  * rigged character arm driven by animation.Track FK angles, then an
    FK->IK blend (rigging.Armature.ik_fk_blend) to a target, with the
    arm tube deformed by linear-blend skinning (rigging.skin) per frame;
  * static teal pillars + ground as reference: pixel centroids prove the
    OBJECTS move and the camera does not.

Animation/rigging are Z-up; pbr_raster is Y-up.  Conversion (x, z, -y)
is a proper rotation, applied to every animated/skinned vertex+normal.

Outputs (own files only, wave28_anim*):
  proof/wave28_anim_f00..f23.png   24 frames, 640x360, 12 fps playback
  proof/wave28_anim_sheet.png      labelled contact sheet (6x4)
  proof/wave28_anim.gif / .mp4     playable sequence
  proof/wave28_anim.json           per-frame metrics + assertions
Run: PYTHONDONTWRITEBYTECODE=1 python3 wave28_anim_proof.py
"""
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from animation import Track                       # noqa: E402
from object_animation import ObjectAnimation, euler_to_quaternion  # noqa: E402
from rigging import Armature, PoseLibrary, skin, skin_normals      # noqa: E402
import pbr_raster as pr                           # noqa: E402

PROOF = HERE / "proof"
FPS, NFRAMES, W, H = 12, 24, 640, 360
DURATION = (NFRAMES - 1) / FPS                    # 1.9167 s of samples
CAMERA = pr.Camera(position=(0.0, 1.75, 6.6), look_at=(0.1, 1.0, 0.0),
                   fov_deg=38.0)                  # fixed for every frame
IK_TARGET = (2.55, 0.0, 2.08)                    # Z-up wrist target


def zup_to_yup(points):
    """(...,3) Z-up -> Y-up: (x, z, -y). Proper rotation, winding kept."""
    p = np.asarray(points, float)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    return ImageFont.truetype(str(path), size) if path.exists() \
        else ImageFont.load_default()


# ------------------------------------------------------------- hero object
def hero_animation():
    anim = ObjectAnimation("HeroCrate", rotation_mode="quaternion")
    anim.key_location(0.0, (-2.45, 0.0, 0.48), "ease_in_out")
    anim.key_location(1.0, (-1.00, 0.0, 1.55), "ease_in_out")
    anim.key_location(2.0, (0.45, 0.0, 0.48))
    anim.key_rotation_quaternion(0.0, euler_to_quaternion((0, 0, 0)),
                                 "ease_in_out")
    anim.key_rotation_quaternion(1.0, euler_to_quaternion((25, 0, 90)),
                                 "ease_in_out")
    anim.key_rotation_quaternion(2.0, euler_to_quaternion((0, 0, 180)))
    anim.key_scale(0.0, 1.0, "ease_in_out")
    anim.key_scale(1.0, 1.18, "ease_in_out")
    anim.key_scale(2.0, 1.0)
    anim.key_delta_location(0.0, (0, 0, 0), "ease_in_out")
    anim.key_delta_location(1.0, (0, 0, 0.12), "ease_in_out")
    anim.key_delta_location(2.0, (0, 0, 0))
    anim.key_custom("charge", 0.0, 0.0)
    anim.key_custom("charge", 2.0, 1.0)
    anim.key_hide_render(0.0, False)
    return anim


# hero rest parts in Z-up local space: (mesh, offset, material)
HERO_PARTS = [
    (pr.box((0.85, 0.85, 0.85)), (0, 0, 0),
     pr.PBRMaterial("#ff5a00", roughness=0.35,
                    emissive="#ff5a00", emissive_strength=0.25)),
    (pr.box((0.90, 0.90, 0.18)), (0, 0, 0.30),          # stripe: shows yaw
     pr.PBRMaterial("#ffffff", roughness=0.4)),
    (pr.sphere(0.17, segments=24, rings=16), (0.34, 0.34, 0.52),
     pr.PBRMaterial("#ffe9d6", roughness=0.25)),        # knob: shows tilt
]


def hero_meshes(matrix_basis):
    """Apply ObjectAnimation.matrix_basis (Z-up 4x4) to hero rest meshes."""
    m = np.asarray(matrix_basis, float)
    rot = m[:3, :3]
    out = []
    for mesh, offset, mat in HERO_PARTS:
        local = mesh.positions + np.asarray(offset, float)
        world_zup = local @ rot.T + m[:3, 3]
        normals = mesh.normals @ rot.T
        normals /= np.maximum(
            np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        out.append((pr.Mesh(zup_to_yup(world_zup), zup_to_yup(normals),
                            mesh.indices), mat))
    return out


# ------------------------------------------------------------------- rig
SHOULDER, ELBOW, WRIST = (2.28, 0, 1.42), (2.73, 0, 1.42), (3.13, 0, 1.42)
SHOULDER_TRACK = Track("shoulder", [(0, -32, "ease_in_out"),
                                    (1.0, 62, "ease_in_out"),
                                    (2.0, 18)])
ELBOW_TRACK = Track("elbow", [(0, 8, "ease_in_out"),
                              (1.0, 58, "ease_in_out"),
                              (2.0, 14)])
IK_TRACK = Track("ik_weight", [(0, 0.0), (1.2, 0.0, "ease_in_out"),
                               (2.0, 1.0)])


def make_armature():
    arm = Armature("WaveRig")
    arm.add_chain(["upper_arm", "forearm"], [SHOULDER, ELBOW, WRIST])
    return arm


def arm_tube_rest(rings=15, sides=12):
    """Tube along the rest arm (shoulder->wrist, +X) with skin weights."""
    verts, normals, weights, idx = [], [], [], []
    for i in range(rings):
        u = i / (rings - 1)
        x = SHOULDER[0] + u * (WRIST[0] - SHOULDER[0])
        radius = 0.105 - 0.035 * u
        # smooth upper->fore blend centred on the elbow (u = 0.529)
        fore = min(1.0, max(0.0, (u - 0.40) / 0.26))
        for j in range(sides):
            a = 2 * math.pi * j / sides
            d = (0.0, math.cos(a), math.sin(a))
            verts.append((x, SHOULDER[1] + radius * d[1],
                          SHOULDER[2] + radius * d[2]))
            normals.append(d)
            weights.append({"upper_arm": 1.0 - fore, "forearm": fore})
    for i in range(rings - 1):
        for j in range(sides):
            a = i * sides + j
            b = i * sides + (j + 1) % sides
            idx += [(a, b, a + sides), (b, b + sides, a + sides)]
    return verts, normals, weights, np.array(idx)


TUBE = arm_tube_rest()
ARM_MAT = pr.PBRMaterial("#ffd23f", roughness=0.45,
                         emissive="#ffd23f", emissive_strength=0.18)


def pose_arm(arm, t):
    """FK tracks -> FK/IK blend. Returns (shoulder_deg, elbow_deg, ik_w,
    ik_distance). Axis (0,-1,0) lifts the +X rest arm toward +Z."""
    arm.reset_pose()
    sh, el, ik_w = (SHOULDER_TRACK.sample(t), ELBOW_TRACK.sample(t),
                    IK_TRACK.sample(t))
    arm.rotate("upper_arm", axis=(0, -1, 0), degrees=sh)
    arm.rotate("forearm", axis=(0, -1, 0), degrees=el)
    result = arm.ik_fk_blend("upper_arm", "forearm", IK_TARGET,
                             pole=(2.75, -1.0, 0.95), ik_weight=ik_w)
    return sh, el, ik_w, result.distance


def rig_meshes(arm):
    verts, normals, weights, idx = TUBE
    posed = skin(verts, weights, arm)                    # LBS deformation
    posed_n = skin_normals(normals, weights, arm)
    meshes = [(pr.Mesh(zup_to_yup(posed), zup_to_yup(posed_n), idx),
               ARM_MAT)]
    wrist = arm.tail("forearm")
    hand = pr.sphere(0.13, segments=24, rings=16)
    meshes.append((pr.Mesh(zup_to_yup(hand.positions + np.asarray(wrist)),
                           zup_to_yup(hand.normals), hand.indices),
                   pr.PBRMaterial("#fff3c4", roughness=0.4)))
    shoulder = pr.sphere(0.14, segments=24, rings=16)
    meshes.append((pr.Mesh(
        zup_to_yup(shoulder.positions + np.asarray(SHOULDER)),
        zup_to_yup(shoulder.normals), shoulder.indices), ARM_MAT))
    return meshes


# ------------------------------------------------------------ static set
def static_items():
    items = [(pr.plane(30), pr.PBRMaterial("#3a4149", roughness=0.85),
              (0, 0, 0))]
    teal = pr.PBRMaterial("#00c8c8", roughness=0.4,
                          emissive="#00c8c8", emissive_strength=0.35)
    for x in (-3.35, 3.55):                              # reference pillars
        items.append((pr.box((0.34, 2.6, 0.34)), teal, (x, 1.3, -1.25)))
        items.append((pr.sphere(0.24, segments=24, rings=16), teal,
                      (x, 2.85, -1.25)))
    # character body (static reference; only its arm is rigged/posed)
    items.append((pr.box((0.56, 0.95, 0.38)),
                  pr.PBRMaterial("#2b6cb0", roughness=0.55),
                  (2.0, 1.02, 0)))                       # torso, Y-up
    items.append((pr.sphere(0.27, segments=32, rings=20),
                  pr.PBRMaterial("#f2c9a0", roughness=0.6),
                  (2.0, 1.82, 0)))                       # head
    for x in (1.84, 2.16):
        items.append((pr.box((0.20, 0.62, 0.24)),
                      pr.PBRMaterial("#26303c", roughness=0.7),
                      (x, 0.31, 0)))                     # legs
    items.append((pr.box((0.16, 0.72, 0.16)),
                  pr.PBRMaterial("#ffd23f", roughness=0.45),
                  (1.66, 1.08, 0)))                      # resting left arm
    return items


def centroid(img, mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None, int(len(xs))
    return [float(xs.mean()), float(ys.mean())], int(len(xs))


def main():
    PROOF.mkdir(exist_ok=True)
    t_start = time.time()
    anim = hero_animation()
    arm = make_armature()
    env = pr.Environment.procedural_sky(sun_dir=(0.45, 0.75, 0.35))
    static = static_items()

    # keyframe ground truth before rendering anything
    assert anim.sample(0.0)["location"] == (-2.45, 0.0, 0.48)
    mid = anim.sample(1.0)
    assert abs(mid["location"][2] - 1.67) < 1e-9, mid      # 1.55 + delta .12
    assert abs(mid["rotation_euler"][2] - 90.0) < 1e-6, mid
    assert abs(anim.sample(2.0)["rotation_euler"][2] - 180.0) < 1e-6
    assert not any(anim.sample(t / 10)["hide_render"] for t in range(21))
    restored = ObjectAnimation.from_dict(
        json.loads(json.dumps(anim.to_dict())))
    assert restored.sample(0.7) == anim.sample(0.7)        # exact round-trip
    pose_arm(arm, 1.0)
    lib = PoseLibrary()
    lib.add("wave_mid", arm)
    saved_wrist = arm.tail("forearm")
    arm.reset_pose()
    lib.apply(arm, "wave_mid")
    assert math.dist(arm.tail("forearm"), saved_wrist) < 1e-9

    frames, rows, hashes = [], [], []
    render_seconds = 0.0
    for i in range(NFRAMES):
        t = i / FPS
        sample = anim.sample(t)
        matrix = anim.matrix_basis(t)
        assert np.allclose([matrix[r][3] for r in range(3)],
                           sample["location"], atol=1e-9)
        sh, el, ik_w, ik_dist = pose_arm(arm, t)
        joints = {"shoulder": arm.head("upper_arm"),
                  "elbow": arm.head("forearm"),
                  "wrist": arm.tail("forearm")}
        bone_err = max(abs(math.dist(joints["shoulder"], joints["elbow"])
                           - 0.45),
                       abs(math.dist(joints["elbow"], joints["wrist"])
                           - 0.40))
        assert bone_err < 1e-9, bone_err

        scene = pr.Scene(env=env)
        scene.light = pr.DirectionalLight(direction=(0.45, 0.75, 0.35),
                                          intensity=3.0)
        for mesh, mat, pos in static:
            scene.add(mesh, mat, position=pos)
        for mesh, mat in hero_meshes(matrix) + rig_meshes(arm):
            scene.add(mesh, mat)                 # already in world space
        t0 = time.time()
        out = pr.render(scene, CAMERA, width=W, height=H,
                        ssao=False, ssr=False, bloom=False, seed=7)
        render_seconds += time.time() - t0
        img = Image.fromarray(out["image"])
        path = PROOF / f"wave28_anim_f{i:02d}.png"
        img.save(path)
        frames.append(img)
        hashes.append(hashlib.sha256(out["image"].tobytes()).hexdigest())

        a = out["image"].astype(int)
        hero_c, hero_n = centroid(a, (a[..., 0] > 170) & (a[..., 1] > 40)
                                  & (a[..., 1] < 150) & (a[..., 2] < 90))
        # pillar tops only (y<90): never occluded by hero/arm, so any
        # centroid drift here would mean the camera moved
        top = a[:90]
        teal_c, teal_n = centroid(top, (top[..., 2] > 140)
                                  & (top[..., 1] > 140)
                                  & (top[..., 0] < 110))
        arm_c, arm_n = centroid(a, (a[..., 0] > 200) & (a[..., 1] > 170)
                                & (a[..., 2] < 110))
        rows.append({
            "frame": i, "t": round(t, 4), "file": path.name,
            "bytes": path.stat().st_size,
            "hero_location": [round(v, 4) for v in sample["location"]],
            "hero_rotation_euler_deg": [round(v, 2)
                                        for v in sample["rotation_euler"]],
            "hero_scale": [round(v, 4) for v in sample["scale"]],
            "hero_charge_custom": round(sample["custom"]["charge"], 4),
            "shoulder_deg": round(sh, 2), "elbow_deg": round(el, 2),
            "ik_weight": round(ik_w, 4),
            "wrist": [round(v, 4) for v in joints["wrist"]],
            "elbow": [round(v, 4) for v in joints["elbow"]],
            "ik_distance_to_target": round(ik_dist, 6),
            "bone_length_error": bone_err,
            "hero_pixel_centroid": hero_c, "hero_pixels": hero_n,
            "static_teal_top_centroid": teal_c, "static_teal_top_pixels": teal_n,
            "arm_pixel_centroid": arm_c, "arm_pixels": arm_n,
        })
        print(f"f{i:02d} t={t:.3f} hero_x={sample['location'][0]:+.2f} "
              f"hero_z={sample['location'][2]:.2f} "
              f"yaw={sample['rotation_euler'][2]:6.1f} "
              f"wrist=({joints['wrist'][0]:.2f},{joints['wrist'][2]:.2f}) "
              f"ik_w={ik_w:.2f} ik_d={ik_dist:.4f}", flush=True)

    # ---- sequence-level assertions: objects move, camera/static do not
    assert len(set(hashes)) == NFRAMES, "every frame must differ"
    diffs = [float(np.abs(np.asarray(frames[i + 1], float)
                          - np.asarray(frames[i], float)).mean())
             for i in range(NFRAMES - 1)]
    assert min(diffs) > 0.3  # eased ends move least, diffs
    hero_xs = [r["hero_pixel_centroid"][0] for r in rows]
    hero_ys = [r["hero_pixel_centroid"][1] for r in rows]
    teal_xs = [r["static_teal_top_centroid"][0] for r in rows]
    teal_ys = [r["static_teal_top_centroid"][1] for r in rows]
    arm_xs = [r["arm_pixel_centroid"][0] for r in rows]
    arm_ys = [r["arm_pixel_centroid"][1] for r in rows]
    assert hero_xs[-1] - hero_xs[0] > 120, hero_xs
    assert min(hero_ys) < hero_ys[0] - 40, hero_ys       # bounce rises
    assert max(teal_xs) - min(teal_xs) < 2, teal_xs      # static reference
    assert max(teal_ys) - min(teal_ys) < 2, teal_ys
    assert (max(arm_xs) - min(arm_xs)) + (max(arm_ys) - min(arm_ys)) > 40
    wrist_travel = sum(math.dist(rows[i]["wrist"], rows[i + 1]["wrist"])
                       for i in range(NFRAMES - 1))
    assert wrist_travel > 1.2, wrist_travel
    final_ik = math.dist(rows[-1]["wrist"], IK_TARGET)
    # last sample t=1.917 (ik_w<1); exact target reached at t=2.0:
    pose_arm(arm, 2.0)
    ik_at_2s = math.dist(arm.tail("forearm"), IK_TARGET)
    assert ik_at_2s < 1e-6, ik_at_2s
    hero_travel = sum(math.dist(rows[i]["hero_location"],
                                rows[i + 1]["hero_location"])
                      for i in range(NFRAMES - 1))

    # ---- labelled contact sheet 6x4
    cols, rows_n, label_h, title_h = 6, 4, 34, 46
    sheet = Image.new("RGB", (cols * W, title_h + rows_n * (H + label_h)),
                      (16, 18, 24))
    d = ImageDraw.Draw(sheet)
    d.text((16, 10), "wave28 anim: FIXED camera | orange crate = "
           "ObjectAnimation (loc+quat+scale+delta) | yellow arm = FK tracks"
           " -> IK blend, LBS-skinned | teal pillars static",
           font=font(21, True), fill=(240, 240, 240))
    for i, (img, r) in enumerate(zip(frames, rows)):
        x, y = (i % cols) * W, title_h + (i // cols) * (H + label_h)
        sheet.paste(img, (x, y))
        d.rectangle([x, y + H, x + W - 1, y + H + label_h - 1],
                    fill=(24, 27, 36))
        d.text((x + 8, y + H + 8),
               f"f{i:02d} t={r['t']:.2f} x={r['hero_location'][0]:+.2f} "
               f"z={r['hero_location'][2]:.2f} "
               f"yaw={r['hero_rotation_euler_deg'][2]:.0f} "
               f"s={r['hero_scale'][0]:.2f} wrist"
               f"({r['wrist'][0]:.2f},{r['wrist'][2]:.2f}) "
               f"ik={r['ik_weight']:.2f}",
               font=font(16), fill=(235, 235, 235))
    sheet_path = PROOF / "wave28_anim_sheet.png"
    sheet.save(sheet_path)

    gif_path = PROOF / "wave28_anim.gif"
    frames[0].save(gif_path, save_all=True, append_images=frames[1:],
                   duration=round(1000 / FPS), loop=0)
    mp4_path = PROOF / "wave28_anim.mp4"
    mp4 = subprocess.run(
        ["ffmpeg", "-y", "-framerate", str(FPS), "-i",
         str(PROOF / "wave28_anim_f%02d.png"), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-r", str(FPS), str(mp4_path)],
        capture_output=True, text=True)
    mp4_ok = mp4.returncode == 0 and mp4_path.exists()

    summary = {
        "wave": "wave28 worker K animation/rigging/object-animation e2e",
        "frames": NFRAMES, "playback_fps": FPS, "duration_s": DURATION,
        "resolution": [W, H],
        "camera_fixed": {"position": list(CAMERA.position),
                         "look_at": list(CAMERA.look_at),
                         "fov_deg": CAMERA.fov_deg},
        "render_seconds_total": round(render_seconds, 2),
        "render_seconds_per_frame": round(render_seconds / NFRAMES, 3),
        "render_fps_throughput": round(NFRAMES / render_seconds, 2),
        "wall_seconds_total": round(time.time() - t_start, 2),
        "hero_travel_m": round(hero_travel, 3),
        "hero_pixel_centroid_x_range": [round(min(hero_xs), 1),
                                        round(max(hero_xs), 1)],
        "hero_pixel_centroid_y_range": [round(min(hero_ys), 1),
                                        round(max(hero_ys), 1)],
        "static_teal_top_centroid_x_span_px": round(max(teal_xs) - min(teal_xs), 2),
        "static_teal_top_centroid_y_span_px": round(max(teal_ys) - min(teal_ys), 2),
        "arm_pixel_centroid_x_range": [round(min(arm_xs), 1),
                                       round(max(arm_xs), 1)],
        "arm_pixel_centroid_y_range": [round(min(arm_ys), 1),
                                       round(max(arm_ys), 1)],
        "wrist_travel_m": round(wrist_travel, 3),
        "ik_target_zup": list(IK_TARGET),
        "ik_distance_last_frame_m": round(final_ik, 4),
        "ik_distance_at_t2_m": ik_at_2s,
        "min_consecutive_frame_mean_abs_diff": round(min(diffs), 3),
        "unique_frame_hashes": len(set(hashes)),
        "mp4_ok": mp4_ok,
        "files": [r["file"] for r in rows] + [sheet_path.name,
                                              gif_path.name,
                                              mp4_path.name if mp4_ok else None],
        "per_frame": rows,
        "checks": "all assertions passed (keyframe values, matrix_basis "
                  "translation, dict round-trip, pose-library round-trip, "
                  "bone lengths, IK target at t=2, distinct frames, hero/"
                  "arm pixel motion vs static teal-top span <2px)",
    }
    json_path = PROOF / "wave28_anim.json"
    json_path.write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items()
                      if k != "per_frame"}, indent=1))
    print("OK", sheet_path, gif_path, mp4_path if mp4_ok else "mp4 FAILED",
          json_path)


if __name__ == "__main__":
    main()
