"""Rigging depth proof: FABRIK/spline IK, DQS vs LBS, FK/IK blend,
corrective shape keys, weight mirror/smooth, retarget.

Ground truths asserted (not eyeballed): FABRIK end within 1e-6 of target
with bone lengths preserved; stretch reaches exactly 1.2x and caps at
+50%; spline end on curve end; LBS ring radius collapses to ~0 under a
180-degree twist blend while DQS keeps full radius; FK/IK blend end
distance decreases monotonically with ik_weight; corrective value ramps
0->1 with elbow angle; mirrored weights are exactly symmetric.
Writes proof/rigging.png + proof/rigging.json.
Run: python proof_rigging.py
"""
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

from rigging import (Armature, ShapeKeys, humanoid, mirror_weights,
                     retarget_pose, skin, skin_normals, smooth_weights)

HERE = Path(__file__).parent
PROOF = HERE / "proof"
W, H = 512, 384          # per panel, 2x2 grid


def panel(draw, ox, oy, title):
    draw.rectangle([ox, oy, ox + W - 1, oy + H - 1], outline=(90, 90, 90))
    draw.text((ox + 10, oy + 8), title, fill=(230, 230, 230))


def xy(p, ox, oy, scale, cx, cy):
    return (ox + cx + p[0] * scale, oy + cy - p[1] * scale)


def chain4():
    arm = Armature()
    arm.add_chain(["a", "b", "c", "d"],
                  [(0, 0, 0), (0.3, 0, 0), (0.6, 0, 0), (0.9, 0, 0),
                   (1.2, 0, 0)])
    return arm


def main():
    PROOF.mkdir(exist_ok=True)
    img = Image.new("RGB", (2 * W, 2 * H), (18, 18, 22))
    draw = ImageDraw.Draw(img)
    out = {}

    # ---- panel 1: FABRIK chain + spline IK spine -------------------------
    panel(draw, 0, 0, "FABRIK 4-bone (cyan) + spline IK (orange), target X")
    arm = chain4()
    target = (0.5, 0.5, 0.2)
    r = arm.solve_ik_chain(["a", "b", "c", "d"], target, pole=(0.5, -1, 0))
    length_err = max(abs(math.dist(r.joints[i], r.joints[i + 1]) - 0.3)
                     for i in range(4))
    assert r.reached and r.distance <= 1e-6, r
    assert length_err < 1e-9, length_err
    pts = [xy(p, 0, 0, 300, 60, 300) for p in r.joints]
    draw.line(pts, fill=(0, 220, 255), width=4)
    for p in pts:
        draw.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5],
                     fill=(0, 220, 255))
    tx, ty = xy(target, 0, 0, 300, 60, 300)
    draw.line([tx - 9, ty - 9, tx + 9, ty + 9], fill=(255, 70, 70), width=3)
    draw.line([tx - 9, ty + 9, tx + 9, ty - 9], fill=(255, 70, 70), width=3)
    arm.reset_pose()
    curve = [(0, 0, 0), (0.4, 0.3, 0), (0.8, 0.3, 0), (1.2, 0, 0)]
    rs = arm.solve_spline_ik(["a", "b", "c", "d"], curve)
    assert rs.reached and rs.distance <= 1e-9, rs
    draw.line([xy(p, 0, 0, 300, 60, 300) for p in curve],
              fill=(120, 90, 40), width=2)
    draw.line([xy(p, 0, 0, 300, 60, 300) for p in rs.joints],
              fill=(255, 160, 40), width=3)
    arm.reset_pose()
    stretch = arm.solve_ik_chain(["a", "b", "c", "d"], (1.44, 0, 0),
                                 stretch=0.5)
    assert stretch.reached and abs(stretch.stretched - 1.2) < 1e-9
    arm.reset_pose()
    capped = arm.solve_ik_chain(["a", "b", "c", "d"], (2.0, 0, 0),
                                stretch=0.5)
    assert not capped.reached and abs(capped.end[0] - 1.8) < 1e-9
    out["fabrik"] = {"distance": r.distance, "iterations": r.iterations,
                     "max_length_error": length_err,
                     "spline_distance": rs.distance,
                     "stretch_factor": stretch.stretched,
                     "stretch_capped_end_x": capped.end[0]}

    # ---- panel 2: DQS vs LBS candy wrapper -------------------------------
    panel(draw, W, 0, "180deg twist blend ring: LBS collapsed (red) vs DQS (green)")
    arm = Armature()
    arm.add_chain(["upper", "fore"], [(0, 0, 0), (0.3, 0, 0), (0.6, 0, 0)])
    arm.rotate("fore", axis=(1, 0, 0), degrees=180)
    ring = [(0.3, 0.1 * math.cos(t), 0.1 * math.sin(t))
            for t in (i * math.pi / 16 for i in range(32))]
    weights = [{"upper": 0.5, "fore": 0.5}] * len(ring)
    lbs = skin(ring, weights, arm)
    dqs = skin(ring, weights, arm, method="dqs")
    lbs_r = max(math.hypot(p[1], p[2]) for p in lbs)
    dqs_r = [math.hypot(p[1], p[2]) for p in dqs]
    assert lbs_r < 1e-6, lbs_r                       # collapsed to axis
    assert max(abs(v - 0.1) for v in dqs_r) < 1e-9   # full radius kept
    normal = skin_normals([(0, 1, 0)], weights[:1], arm, method="dqs")[0]
    assert math.dist(normal, (0, 0, 1)) < 1e-9       # halfway rotation
    for pts_, colour in ((ring, (110, 110, 110)), (lbs, (255, 70, 70)),
                         (dqs, (60, 230, 120))):
        draw.line([xy((p[1], p[2], 0), W, 0, 1100, W // 2, H // 2 + 20)
                   for p in pts_] + [xy((pts_[0][1], pts_[0][2], 0),
                                         W, 0, 1100, W // 2, H // 2 + 20)],
                  fill=colour, width=3)
    # Vertex-0 markers: rest at +Y (top), DQS rotated 90deg to +Z (right
    # in this YZ view), LBS collapsed to the centre dot.
    for pts_, colour in ((ring, (200, 200, 200)), (dqs, (60, 230, 120))):
        mx, my = xy((pts_[0][1], pts_[0][2], 0), W, 0, 1100, W // 2,
                    H // 2 + 20)
        draw.ellipse([mx - 7, my - 7, mx + 7, my + 7], fill=colour)
    cx, cy = W + W // 2, H // 2 + 20
    draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(255, 70, 70))
    out["twist"] = {"lbs_max_radius": lbs_r,
                    "dqs_radius": sum(dqs_r) / len(dqs_r),
                    "rest_radius": 0.1, "dqs_normal": list(normal)}

    # ---- panel 3: FK/IK switch on humanoid arm ---------------------------
    panel(draw, 0, H, "humanoid arm FK->IK blend (0 / 0.5 / 1), target X")
    goal = (0.30, 0.30, 1.20)
    distances = []
    for weight, colour in ((0.0, (150, 150, 150)), (0.5, (255, 200, 60)),
                           (1.0, (0, 220, 255))):
        arm = humanoid()
        arm.rotate("upper_arm.L", (0, 0, 1), 20)     # FK pose
        res = arm.ik_fk_blend("upper_arm.L", "forearm.L", goal,
                              pole=(0.3, -1, 1.4), ik_weight=weight)
        distances.append(res.distance)
        joints = [arm.head("upper_arm.L"), arm.head("forearm.L"),
                  arm.tail("forearm.L")]
        # Project X/Z (side view): y is depth, shown as x-offset.
        pts = [(40 + (p[0] + 0.4 * p[1]) * 560, H + 360 - p[2] * 240)
               for p in joints]
        draw.line(pts, fill=colour, width=4)
        for p in pts:
            draw.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4],
                         fill=colour)
    assert distances[0] > distances[1] > distances[2], distances
    assert distances[2] <= 1e-6
    tx, ty = 40 + (goal[0] + 0.4 * goal[1]) * 560, H + 360 - goal[2] * 240
    draw.line([tx - 9, ty - 9, tx + 9, ty + 9], fill=(255, 70, 70), width=3)
    draw.line([tx - 9, ty + 9, tx + 9, ty - 9], fill=(255, 70, 70), width=3)
    out["ik_fk_blend_distances"] = distances

    # ---- panel 4: corrective shape key + weight tools + retarget ---------
    panel(draw, W, H, "corrective bulge driven by elbow angle (0/45/90deg)")
    base = [(0.1 * i, 0.05 * math.sin(i), 0) for i in range(9)]
    keys = ShapeKeys(base)
    keys.add_delta("bulge",
                   [(0, 0.12 * math.exp(-((i - 4) ** 2) / 4.0), 0)
                    for i in range(9)],
                   mask={i: 1.0 for i in range(9)})
    keys.add("smile", [(x, y + 0.03, z) for x, y, z in base])
    keys.add("grin", [(x, y + 0.09, z) for x, y, z in base],
             relative_to="smile")
    assert math.dist(keys.blend({"smile": 1, "grin": 1})[0],
                     (base[0][0], base[0][1] + 0.09, 0)) < 1e-9
    corrective = []
    for angle, colour in ((0, (150, 150, 150)), (45, (255, 200, 60)),
                          (90, (60, 230, 120))):
        arm = humanoid()
        arm.rotate("forearm.L", (0, 0, 1), angle)
        value = keys.drive("bulge", arm.pose_angle("forearm.L"), 0, 90)
        corrective.append(value)
        pts = [xy(p, W, H, 420, 70, 300) for p in keys.blend()]
        draw.line(pts, fill=colour, width=3)
        for p in pts:
            draw.ellipse([p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3],
                         fill=colour)
    assert all(abs(a-b) < 1e-9 for a, b in zip(corrective, [0.0, 0.5, 1.0])), corrective

    verts = [(0.5, 0, 1), (-0.5, 0, 1), (0.2, 0, 0), (-0.2, 0, 0)]
    weights = [{"upper_arm.L": 1}, {"upper_arm.R": 0.2, "hips": 0.8},
               {"thigh.L": 0.7, "hips": 0.3}, {"thigh.R": 0.1, "hips": 0.9}]
    mirrored = mirror_weights(weights, verts)
    mirror_err = abs(mirrored[0]["upper_arm.L"] - 0.2)
    assert mirror_err < 1e-12
    rough = [{"a": 1}, {"a": 1}, {"b": 1}, {"b": 1}]
    smoothed = smooth_weights(rough, neighbors=[[1], [0, 2], [1, 3], [2]],
                              iterations=3, factor=0.5)
    spread_before = max(w.get("a", 0) for w in rough) \
        - min(w.get("a", 0) for w in rough)
    spread_after = max(w.get("a", 0) for w in smoothed) \
        - min(w.get("a", 0) for w in smoothed)
    assert spread_after < spread_before
    src, dst = humanoid(1.8), humanoid(0.9)
    src.rotate("upper_arm.L", (0, 1, 0), -45)
    retarget_pose(src, dst, location_scale=0.5)
    angle_err = abs(dst.pose_angle("upper_arm.L")
                    - src.pose_angle("upper_arm.L"))
    assert angle_err < 1e-9
    out["shape_keys"] = {"corrective_values": corrective,
                         "relative_grin_total_offset": 0.09}
    out["weights"] = {"mirror_error": mirror_err,
                      "smooth_spread_before": spread_before,
                      "smooth_spread_after": spread_after}
    out["retarget_angle_error_deg"] = angle_err

    img.save(PROOF / "rigging.png")
    (PROOF / "rigging.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"wrote {PROOF / 'rigging.png'} and {PROOF / 'rigging.json'}")


if __name__ == "__main__":
    main()
