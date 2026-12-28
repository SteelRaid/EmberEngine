"""Matchmove depth proof: solve a camera from 2D tracks alone.

Synthetic ground truth throughout: an orbiting camera (8 frames, 70
points incl. a floor grid) with 0.4px marker noise, 12% missing
observations and gross outliers is reconstructed with NO known 3D
points -- essential-matrix bootstrap, PnP registration, sparse-LM
bundle adjustment jointly refining focal/principal/distortion from a
rough guess.  Then Set Scale + Set Floor, a tripod (rotation-only)
solve, a rigid-object solve, plane-sweep depth between two solved
views, and COLMAP export.  Writes proof/matchmove.json/.png and
proof/colmap_matchmove/.  Run: python proof_tracking_matchmove.py
"""
import json
import math
import random
import time
from pathlib import Path

from tracking import (Intrinsics, align_similarity, apply_similarity,
                      auto_track, depth_from_views, export_colmap,
                      make_camera_pose, orient_reconstruction,
                      project_points, reconstruct,
                      set_scale, solve_object, solve_tripod)

HERE = Path(__file__).parent
PROOF = HERE / "proof"


def rotation_error_deg(r, r_true):
    err = [[sum(r[i][m] * r_true[j][m] for m in range(3))
            for j in range(3)] for i in range(3)]
    return math.degrees(math.acos(
        max(-1.0, min(1.0, (err[0][0] + err[1][1] + err[2][2] - 1) / 2))))


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.time()
    report = {}

    # ---- 1. matchmove from tracks alone, rough intrinsics guess
    k_true = Intrinsics(620, 620, 318, 182, 640, 360,
                        k1=-0.14, k2=0.02, p1=0.004, p2=-0.003)
    rng = random.Random(1)
    points = [(rng.uniform(-2.5, 2.5), rng.uniform(-1, 2),
               rng.uniform(0.1, 2.2)) for _ in range(55)]
    floor_idx = list(range(55, 70))
    points += [(x, y, 0.0) for x in (-2, -1, 0, 1, 2)
               for y in (-0.5, 0.5, 1.5)]
    poses = [make_camera_pose((4 * math.sin(a), -6.2 * math.cos(a * 0.7),
                               2.6), (0, 0.5, 0.9), k_true)
             for a in [i * 0.13 - 0.45 for i in range(8)]]
    rng = random.Random(4)
    tracks = []
    for pt in points:
        col = []
        for pose in poses:
            uv = project_points([pt], pose, k_true)[0]
            if uv is None or rng.random() < 0.12:
                col.append(None)
            else:
                col.append((uv[0] + rng.gauss(0, 0.4),
                            uv[1] + rng.gauss(0, 0.4)))
        tracks.append(col)
    tracks[3][2] = (8.0, 8.0)      # gross outliers
    tracks[20][6] = (632.0, 20.0)
    k_rough = Intrinsics(590, 590, 320, 180, 640, 360)
    rec = reconstruct(tracks, k_rough, refine_focal="single",
                      refine_principal=True, refine_distortion=True,
                      max_rmse_px=2.0)
    known = rec.reconstructed_points
    scale, rot, trans, point_rmse = align_similarity(
        [rec.points[i] for i in known], [points[i] for i in known])
    aligned_cams, aligned_points = apply_similarity(
        rec.cameras, rec.points, scale, rot, trans)
    cam_errs = [math.dist(c.position, p.position)
                for c, p in zip(aligned_cams, poses)]
    rot_errs = [rotation_error_deg(c.rotation, p.rotation)
                for c, p in zip(aligned_cams, poses)]
    report["reconstruct"] = {
        **rec.summary(),
        "true_fx": k_true.fx, "true_k1": k_true.k1,
        "point_rmse_m_after_alignment": round(point_rmse, 4),
        "camera_position_error_m_mean": round(sum(cam_errs) / len(cam_errs), 4),
        "camera_position_error_m_max": round(max(cam_errs), 4),
        "camera_rotation_error_deg_max": round(max(rot_errs), 4),
    }
    print("reconstruct:", report["reconstruct"])

    # Same tracks with the true intrinsics known: isolates how much of
    # the camera error is focal/distortion coupling (weakly identifiable
    # at this FOV) vs the solve itself.
    rec_known = reconstruct(tracks, k_true, max_rmse_px=2.0)
    known_k = rec_known.reconstructed_points
    s_k, r_k, t_k, point_rmse_k = align_similarity(
        [rec_known.points[i] for i in known_k],
        [points[i] for i in known_k])
    cams_k, _ = apply_similarity(rec_known.cameras, rec_known.points,
                                 s_k, r_k, t_k)
    report["reconstruct_known_intrinsics"] = {
        **rec_known.summary(),
        "point_rmse_m_after_alignment": round(point_rmse_k, 4),
        "camera_position_error_m_mean": round(
            sum(math.dist(c.position, p.position)
                for c, p in zip(cams_k, poses)) / len(poses), 4),
    }
    print("reconstruct (known K):",
          report["reconstruct_known_intrinsics"])

    # ---- 2. Set Scale (floor grid spacing 1m) + Set Floor / origin / axis
    a, b = floor_idx[0], floor_idx[3]          # (-2,-0.5,0) -> (1,-0.5,0)
    scaled = set_scale(rec, a, b, 3.0)
    oriented = orient_reconstruction(scaled, a, x_axis=b,
                                     floor_points=floor_idx)
    floor_z = [oriented.points[i][2] for i in floor_idx
               if oriented.points[i] is not None]
    report["scale_orient"] = {
        "scaled_distance_m": round(math.dist(oriented.points[a],
                                             oriented.points[b]), 4),
        "floor_z_mean_m": round(sum(floor_z) / len(floor_z), 4),
        "floor_z_max_abs_m": round(max(abs(z) for z in floor_z), 4),
        "origin_xy": [round(oriented.points[a][0], 6),
                      round(oriented.points[a][1], 6)],
    }
    print("scale/orient:", report["scale_orient"])

    # ---- 3. tripod (rotation-only) solve with focal refinement
    k_tripod = Intrinsics(600, 600, 320, 180, 640, 360)
    rng = random.Random(2)
    far = [(rng.uniform(-2, 2), rng.uniform(2, 5), rng.uniform(0, 2))
           for _ in range(50)]
    tripod_poses = []
    for i in range(7):
        yaw = math.radians(-12 + 4 * i)
        tripod_poses.append(make_camera_pose(
            (0, 0, 1.6), (math.sin(yaw) * 10, math.cos(yaw) * 10,
                          1.6 + 0.3 * math.sin(i)), k_tripod))
    rng = random.Random(5)
    tripod_tracks = []
    for pt in far:
        col = []
        for pose in tripod_poses:
            uv = project_points([pt], pose, k_tripod)[0]
            col.append((uv[0] + rng.gauss(0, 0.3),
                        uv[1] + rng.gauss(0, 0.3))
                       if uv and 0 < uv[0] < 640 and 0 < uv[1] < 360
                       else None)
        tripod_tracks.append(col)
    tripod = solve_tripod(tripod_tracks,
                          Intrinsics(585, 585, 320, 180, 640, 360),
                          refine_focal=True)
    tripod_rot_errs = []
    for f in range(7):
        gt = [[sum(tripod_poses[f].rotation[i][m]
                   * tripod_poses[0].rotation[j][m] for m in range(3))
               for j in range(3)] for i in range(3)]
        tripod_rot_errs.append(rotation_error_deg(tripod.rotations[f], gt))
    report["tripod"] = {**tripod.summary(), "true_fx": 600,
                        "rotation_error_deg_max":
                            round(max(tripod_rot_errs), 4)}
    print("tripod:", report["tripod"])

    # ---- 4. rigid object solve
    obj = [(x, y, z) for x in (-0.3, 0.3) for y in (-0.2, 0.2)
           for z in (0.0, 0.4)]
    cam = make_camera_pose((0, -5, 1.5), (0, 0, 0.8), k_tripod)
    tracks2d, truth = [], []
    rng = random.Random(9)
    for f in range(5):
        ang = math.radians(15 * f)
        rot_o = ((math.cos(ang), -math.sin(ang), 0),
                 (math.sin(ang), math.cos(ang), 0), (0, 0, 1))
        pos = (0.2 * f - 0.4, 0.1 * f, 0.5)
        truth.append(pos)
        world = [(rot_o[0][0] * p[0] + rot_o[0][1] * p[1] + pos[0],
                  rot_o[1][0] * p[0] + rot_o[1][1] * p[1] + pos[1],
                  p[2] + pos[2]) for p in obj]
        tracks2d.append([(u + rng.gauss(0, 0.3), v + rng.gauss(0, 0.3))
                         for u, v in project_points(world, cam, k_tripod)])
    solved_obj = solve_object(obj, tracks2d, cam, k_tripod)
    obj_errs = [math.dist(o.position, pos)
                for o, pos in zip(solved_obj, truth)]
    report["object"] = {"frames": len(solved_obj),
                        "position_error_m_max": round(max(obj_errs), 4)}
    print("object:", report["object"])

    # ---- 5. plane-sweep depth between two views of a textured wall
    w, h = 160, 120
    k_depth = Intrinsics(220, 220, w / 2, h / 2, w, h)
    rng = random.Random(7)
    grids = []
    for spacing, amp in ((0.35, 75.0), (0.16, 38.0)):
        grids.append((spacing, amp, [[rng.uniform(-1, 1)
                                      for _ in range(40)]
                                     for _ in range(40)]))

    def tex(u, v):
        total = 128.0
        for spacing, amp, grid in grids:
            gx, gy = u / spacing + 10, v / spacing + 10
            x0, y0 = int(gx), int(gy)
            fx, fy = gx - x0, gy - y0
            sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
            top = grid[y0][x0] * (1 - sx) + grid[y0][x0 + 1] * sx
            bot = grid[y0 + 1][x0] * (1 - sx) + grid[y0 + 1][x0 + 1] * sx
            total += amp * (top * (1 - sy) + bot * sy)
        return total

    def render(pose):
        frame = []
        for py in range(h):
            row = []
            for px in range(w):
                bearing = ((px - k_depth.cx) / k_depth.fx,
                           (py - k_depth.cy) / k_depth.fy, 1.0)
                d = [sum(pose.rotation[m][i] * bearing[m]
                         for m in range(3)) for i in range(3)]
                t = (2.0 - pose.position[1]) / d[1]
                hit = [pose.position[i] + d[i] * t for i in range(3)]
                row.append(tex(hit[0], hit[2]))
            frame.append(row)
        return frame

    pose_a = make_camera_pose((-0.6, -3, 1.2), (0, 2, 1.0), k_depth)
    pose_b = make_camera_pose((0.7, -3, 1.3), (0, 2, 1.0), k_depth)
    depth_map = depth_from_views(render(pose_a), render(pose_b),
                                 pose_a, pose_b, k_depth,
                                 depth_range=(3, 8), steps=40, stride=2)
    report["depth"] = {**depth_map.summary(), "true_wall_depth_m": 5.04}
    print("depth:", report["depth"])

    # ---- 6. end to end: rendered frames -> auto_track -> reconstruct
    w2, h2 = 176, 132
    k_e2e = Intrinsics(220, 220, w2 / 2, h2 / 2, w2, h2)
    rng = random.Random(11)
    tex_grids = {}
    for name in ("wall", "floor", "side"):
        tex_grids[name] = [(spacing, amp,
                            [[rng.uniform(-1, 1) for _ in range(40)]
                             for _ in range(40)])
                           for spacing, amp in ((0.35, 75.0), (0.16, 38.0))]

    def tex2(name, u, v):
        total = 128.0
        for spacing, amp, grid in tex_grids[name]:
            gx, gy = u / spacing + 10, v / spacing + 10
            x0, y0 = int(gx), int(gy)
            fx, fy = gx - x0, gy - y0
            sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
            top = grid[y0][x0] * (1 - sx) + grid[y0][x0 + 1] * sx
            bot = grid[y0 + 1][x0] * (1 - sx) + grid[y0 + 1][x0 + 1] * sx
            total += amp * (top * (1 - sy) + bot * sy)
        return total

    def render_room(pose):
        frame = []
        for py in range(h2):
            row = []
            for px in range(w2):
                bearing = ((px - k_e2e.cx) / k_e2e.fx,
                           (py - k_e2e.cy) / k_e2e.fy, 1.0)
                d = [sum(pose.rotation[m][i] * bearing[m]
                         for m in range(3)) for i in range(3)]
                best = None
                for axis, val, name in ((1, 2.0, "wall"), (2, 0.0, "floor"),
                                        (0, -2.5, "side")):
                    if abs(d[axis]) < 1e-9:
                        continue
                    t = (val - pose.position[axis]) / d[axis]
                    if t <= 0:
                        continue
                    hit = [pose.position[i] + d[i] * t for i in range(3)]
                    u, v = ((hit[0], hit[2]) if name == "wall" else
                            (hit[0], hit[1]) if name == "floor" else
                            (hit[1], hit[2]))
                    if best is None or t < best[0]:
                        best = (t, tex2(name, u, v))
                row.append(best[1] if best else 0.0)
            frame.append(row)
        return frame

    e2e_poses = [make_camera_pose((-1.2 + 0.45 * i, -3.2, 1.4),
                                  (0, 2, 0.9), k_e2e) for i in range(6)]
    e2e_frames = [render_room(p) for p in e2e_poses]
    auto_tracks = auto_track(e2e_frames, max_features=70, min_distance=9)
    long_tracks = [t for t in auto_tracks if t.tracked_count >= 5]
    # No keyframes forced: reconstruct scores candidate bootstrap pairs
    # itself (a forced widest pair is worse here -- KLT drift grows
    # with frame gap).
    e2e_rec = reconstruct(long_tracks, k_e2e, max_rmse_px=2.0)
    s_e, r_e, t_e, cam_rmse_e = align_similarity(
        [c.position for c in e2e_rec.cameras],
        [p.position for p in e2e_poses])
    report["end_to_end_auto_track"] = {
        "auto_tracks": len(auto_tracks), "long_tracks": len(long_tracks),
        **e2e_rec.summary(),
        "camera_centre_align_rmse_m": round(cam_rmse_e, 4),
    }
    print("end-to-end:", report["end_to_end_auto_track"])

    # ---- 7. COLMAP export
    report["colmap"] = export_colmap(rec, PROOF / "colmap_matchmove")
    print("colmap:", report["colmap"])

    report["seconds"] = round(time.time() - t0, 2)
    (PROOF / "matchmove.json").write_text(json.dumps(report, indent=2))

    # ---- PNG: top-down + side GT vs solved, depth map, stats
    from PIL import Image, ImageDraw
    panel_w, panel_h = 420, 320
    sheet = Image.new("RGB", (panel_w * 2, panel_h * 2), (16, 16, 20))
    draw = ImageDraw.Draw(sheet)

    def scatter(ox, oy, gt_pts, solved_pts, gt_cams, solved_cams,
                axes, label):
        all_pts = gt_pts + solved_pts + gt_cams + solved_cams
        lo = [min(p[axes[i]] for p in all_pts) for i in range(2)]
        hi = [max(p[axes[i]] for p in all_pts) for i in range(2)]
        span = [max(hi[i] - lo[i], 1e-6) for i in range(2)]

        def xy(p):
            return (ox + 20 + (p[axes[0]] - lo[0]) / span[0]
                    * (panel_w - 40),
                    oy + panel_h - 20 - (p[axes[1]] - lo[1]) / span[1]
                    * (panel_h - 50))
        for p in gt_pts:
            x, y = xy(p)
            draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(120, 120, 130))
        for p in solved_pts:
            x, y = xy(p)
            draw.ellipse([x - 2, y - 2, x + 2, y + 2],
                         outline=(80, 255, 120))
        draw.line([xy(p) for p in gt_cams], fill=(255, 200, 60), width=2)
        draw.line([xy(p) for p in solved_cams], fill=(80, 255, 120),
                  width=2)
        for p in gt_cams:
            x, y = xy(p)
            draw.ellipse([x - 4, y - 4, x + 4, y + 4],
                         outline=(255, 200, 60), width=2)
        draw.text((ox + 8, oy + 6), label, fill=(255, 255, 255))

    gt_pts = [points[i] for i in known]
    solved_pts = [aligned_points[i] for i in known]
    scatter(0, 0, gt_pts, solved_pts,
            [p.position for p in poses],
            [c.position for c in aligned_cams], (0, 1),
            "top-down: GT grey/amber vs solved green")
    scatter(panel_w, 0, gt_pts, solved_pts,
            [p.position for p in poses],
            [c.position for c in aligned_cams], (0, 2),
            "front (X-Z): GT vs solved")
    # depth panel
    ox, oy = 0, panel_h
    rows, cols = len(depth_map.depth), len(depth_map.depth[0])
    for r in range(rows):
        for c in range(cols):
            d = depth_map.depth[r][c]
            if d is None:
                colour = (0, 0, 0)
            else:
                t = max(0.0, min(1.0, (d - 3.5) / 3.0))
                colour = (int(255 * t), int(180 * (1 - abs(t - 0.5) * 2)),
                          int(255 * (1 - t)))
            x0 = ox + c * panel_w // cols
            y0 = oy + 24 + r * (panel_h - 24) // rows
            draw.rectangle([x0, y0, x0 + panel_w // cols + 1,
                            y0 + (panel_h - 24) // rows + 1], fill=colour)
    draw.text((ox + 8, oy + 6),
              f"plane-sweep depth (median "
              f"{report['depth']['median_depth']}m, wall 5.04m)",
              fill=(255, 255, 255))
    # stats panel
    ox, oy = panel_w, panel_h
    lines = [
        "matchmove from 2D tracks alone",
        f"registered {report['reconstruct']['registered']}/8 frames, "
        f"{report['reconstruct']['points']}/70 points",
        f"reprojection RMSE {report['reconstruct']['rmse_px']} px",
        f"camera error mean "
        f"{report['reconstruct']['camera_position_error_m_mean']} m, "
        f"rot max {report['reconstruct']['camera_rotation_error_deg_max']} deg",
        f"point RMSE {report['reconstruct']['point_rmse_m_after_alignment']} m",
        f"known-K camera error mean "
        f"{report['reconstruct_known_intrinsics']['camera_position_error_m_mean']} m",
        f"focal {k_rough.fx:.0f} guess -> "
        f"{report['reconstruct']['fx']} (true {k_true.fx:.0f})",
        f"k1 {report['reconstruct']['k1']} (true {k_true.k1})",
        f"floor z max {report['scale_orient']['floor_z_max_abs_m']} m "
        f"after Set Floor",
        f"tripod rot err max {report['tripod']['rotation_error_deg_max']} deg, "
        f"fx 585->{report['tripod']['fx']} (true 600)",
        f"object pos err max {report['object']['position_error_m_max']} m",
        f"depth valid {report['depth']['valid_fraction']}, "
        f"median {report['depth']['median_depth']} m",
    ]
    for i, line in enumerate(lines):
        draw.text((ox + 12, oy + 14 + i * 24), line,
                  fill=(255, 255, 255) if i == 0 else (200, 210, 220))
    sheet.save(PROOF / "matchmove.png")
    print("wrote proof/matchmove.json/.png + colmap_matchmove/ in",
          report["seconds"], "s")


if __name__ == "__main__":
    main()
