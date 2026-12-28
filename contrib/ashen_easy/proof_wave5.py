"""Wave5 proof: marker tracking -> camera solve -> triangulation -> mocap.

Synthetic ground truth throughout (no claimed real footage): a known
camera moves past 12 known 3D markers; markers are rendered as dots,
tracked from frame-0 seeds only, solved per frame, and compared with
the true camera path.  BVH mocap FK + retarget errors are measured
against the clip's own joint positions.  Writes proof/wave5_*.png/json.
Run: python proof_wave5.py
"""
import json
import math
import random
from pathlib import Path

from tracking import (Intrinsics, bundle_adjust, load_bvh, make_camera_pose,
                      mocap_to_armature, project_points,
                      retarget_to_armature, solve_camera,
                      solve_camera_sequence, track_markers, triangulate)
from tests.test_tracking import BVH

HERE = Path(__file__).parent
W, H, FRAMES = 320, 180, 24
K = Intrinsics(300, 300, W / 2, H / 2, W, H)
rng = random.Random(7)
MARKERS = [(x, y, z) for x in (-1.5, -0.5, 0.5, 1.5)
           for y, z in ((-0.8, 0.2), (0.4, 1.0), (-0.2, 1.7))]
SIGMA = [2.0 + 0.35 * i for i in range(len(MARKERS))]  # distinct dots


def true_pose(f):
    t = f / (FRAMES - 1)
    pos = (2.6 - 2.0 * t, -6.4 + 0.7 * math.sin(t * math.pi), 2.3 + 0.5 * t)
    return make_camera_pose(pos, (0, 0, 0.8), K)


def render_frame(pose):
    frame = [[18.0 + 0.05 * x for x in range(W)] for _ in range(H)]
    for (u, v), sigma in zip(project_points(MARKERS, pose, K), SIGMA):
        assert 12 < u < W - 12 and 12 < v < H - 12, (u, v)
        r = int(sigma * 3)
        for y in range(max(0, int(v) - r), min(H, int(v) + r + 1)):
            for x in range(max(0, int(u) - r), min(W, int(u) + r + 1)):
                frame[y][x] += 220 * math.exp(
                    -((x - u) ** 2 + (y - v) ** 2) / (2 * sigma ** 2))
    return frame


def main():
    poses = [true_pose(f) for f in range(FRAMES)]
    frames = [render_frame(p) for p in poses]
    seeds = {f"m{i}": uv for i, uv in
             enumerate(project_points(MARKERS, poses[0], K))}
    tracks = track_markers(frames, seeds, template_radius=6,
                           search_radius=14, min_score=0.5,
                           centroid_refine=True)
    track_err, tracked = [], 0
    per_frame_uv = []
    for f in range(FRAMES):
        truth = project_points(MARKERS, poses[f], K)
        row = []
        for i, name in enumerate(seeds):
            pos = tracks[name].positions[f]
            row.append(pos)
            if pos is not None:
                tracked += 1
                track_err.append(math.dist(pos, truth[i]))
        per_frame_uv.append(row)
    solves = solve_camera_sequence(MARKERS, per_frame_uv, K,
                                   ransac=True, ransac_iterations=80)
    pos_err = [math.dist(s.position, p.position)
               for s, p in zip(solves, poses) if s]
    rmse = [s.rmse_px for s in solves if s]

    # triangulation from first+last solved cameras, one held-out point
    held = (0.4, -0.3, 1.1)
    tri, tri_rmse = triangulate(
        [(solves[0], None, project_points([held], poses[0], K)[0]),
         (solves[-1], None, project_points([held], poses[-1], K)[0])])

    # bundle adjust 3 solved cameras + noisy points
    obs = [per_frame_uv[f] for f in (0, 12, 23)]
    noisy = [tuple(c + rng.gauss(0, 0.02) for c in p) for p in MARKERS]
    _, ba_points, ba_before, ba_after = bundle_adjust(
        [solves[f] for f in (0, 12, 23)], noisy, obs)
    ba_point_err = sum(math.dist(a, b)
                       for a, b in zip(ba_points, MARKERS)) / len(MARKERS)

    # mocap: BVH FK + armature + retarget
    clip = load_bvh(BVH)
    arm = mocap_to_armature(clip, 0)
    from rigging import Armature
    rig = Armature("rig")
    rig.add_bone("spine", (0, 0, 1.0), (0, 0, 1.2))
    rig.add_bone("head", (0, 0, 1.2), (0, 0, 1.5), parent="spine")
    retarget_err = retarget_to_armature(
        clip, rig, {"spine": ("Hips", "Spine"), "head": ("Spine", "Head")},
        frame=1)

    stats = {
        "synthetic_ground_truth": True,
        "frames": FRAMES, "markers": len(MARKERS), "image": [W, H],
        "tracked_points": tracked, "tracked_of": FRAMES * len(MARKERS),
        "track_mean_err_px": round(sum(track_err) / len(track_err), 4),
        "track_max_err_px": round(max(track_err), 4),
        "solved_frames": len(pos_err),
        "camera_pos_mean_err_m": round(sum(pos_err) / len(pos_err), 5),
        "camera_pos_max_err_m": round(max(pos_err), 5),
        "solve_rmse_mean_px": round(sum(rmse) / len(rmse), 4),
        "triangulation_err_m": round(math.dist(tri, held), 5),
        "triangulation_rmse_px": round(tri_rmse, 4),
        "bundle_rmse_before_px": round(ba_before, 4),
        "bundle_rmse_after_px": round(ba_after, 4),
        "bundle_point_mean_err_m": round(ba_point_err, 5),
        "mocap": clip.summary(),
        "mocap_armature_bones": arm.names,
        "retarget_tail_err_m": {k: round(v, 6)
                                for k, v in retarget_err.items()},
        "limits": "synthetic dots, known 3D markers + intrinsics; "
                  "no auto-detection/SLAM, no real footage tested",
    }
    out = HERE / "proof"
    out.mkdir(exist_ok=True)
    (out / "wave5_tracking.json").write_text(json.dumps(stats, indent=2))
    _png(frames, tracks, seeds, poses, solves, clip, stats,
         out / "wave5_tracking.png")
    print(json.dumps(stats, indent=2))


def _png(frames, tracks, seeds, poses, solves, clip, stats, path):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (960, 540), (16, 18, 24))
    d = ImageDraw.Draw(img)
    # panel 1: tracked markers, frame 12
    f = 12
    for y in range(H):
        for x in range(W):
            v = int(max(0, min(255, frames[f][y][x])))
            img.putpixel((x + 10, y + 30), (v, v, v))
    for name in seeds:
        pos = tracks[name].positions[f]
        if pos:
            x, y = pos[0] + 10, pos[1] + 30
            d.ellipse([x - 5, y - 5, x + 5, y + 5], outline=(80, 255, 140))
    d.text((10, 8), f"tracked markers frame {f} "
           f"(mean err {stats['track_mean_err_px']} px)", fill=(230, 230, 230))
    # panel 2: true vs solved camera path, top-down (x right, y up)
    ox, oy, s = 510, 75, 20
    d.text((350, 8), "camera path top-down: true=white solved=green",
           fill=(230, 230, 230))
    d.rectangle([350, 30, 670, 210], outline=(90, 90, 110))
    for p in MARKERS:
        d.ellipse([ox + p[0] * s - 2, oy - p[1] * s - 2,
                   ox + p[0] * s + 2, oy - p[1] * s + 2], fill=(255, 190, 80))
    for seq, colour in (([p.position for p in poses], (240, 240, 240)),
                        ([s_.position for s_ in solves if s_],
                         (80, 255, 140))):
        pts = [(ox + p[0] * s, oy - p[1] * s) for p in seq]
        d.line(pts, fill=colour, width=5 if colour[0] > 200 else 2)
    # panel 3: mocap skeletons, 3 frames (x right, z up)
    d.text((700, 8), "BVH mocap FK (3 frames)", fill=(230, 230, 230))
    bones = [(j.parent, j.name) for j in clip.joints if j.parent]
    for fi, colour in ((0, (120, 180, 255)), (1, (255, 190, 80)),
                       (2, (80, 255, 140))):
        pos = clip.joint_positions(fi)
        for a, b in bones:
            d.line([(760 + pos[a][0] * 90, 200 - pos[a][2] * 90),
                    (760 + pos[b][0] * 90, 200 - pos[b][2] * 90)],
                   fill=colour, width=3)
    lines = [
        f"tracked {stats['tracked_points']}/{stats['tracked_of']}  "
        f"max err {stats['track_max_err_px']} px",
        f"solved {stats['solved_frames']}/{stats['frames']} frames  "
        f"cam pos err mean {stats['camera_pos_mean_err_m']} m  "
        f"max {stats['camera_pos_max_err_m']} m",
        f"solve RMSE mean {stats['solve_rmse_mean_px']} px   "
        f"triangulation err {stats['triangulation_err_m']} m",
        f"bundle RMSE {stats['bundle_rmse_before_px']} -> "
        f"{stats['bundle_rmse_after_px']} px   "
        f"point err {stats['bundle_point_mean_err_m']} m",
        f"mocap {stats['mocap']}  retarget err {stats['retarget_tail_err_m']}",
        "synthetic ground truth only -- no real footage / SLAM claim",
    ]
    for i, line in enumerate(lines):
        d.text((10, 250 + i * 26), line, fill=(210, 220, 235))
    img.save(path)


if __name__ == "__main__":
    main()
