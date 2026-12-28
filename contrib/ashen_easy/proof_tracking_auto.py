"""Wave8 tracking proof: auto Shi-Tomasi + KLT, planar homography
tracking, stabilization -- all against synthetic ground truth.

A value-noise texture is warped by known transforms: subpixel shift
(KLT accuracy), a perspective quad sequence (planar corners vs truth),
and a pan + high-frequency jitter path (stabilization jitter before /
after).  Writes proof/wave8_tracking.json/png.
Run: python proof_tracking_auto.py
"""
import json
import math
import random
import time
from pathlib import Path

from tracking import (auto_track, detect_features, estimate_homography,
                      klt_track, stabilize, track_planar, warp_frame,
                      warp_points)

HERE = Path(__file__).parent
PROOF = HERE / "proof"
W, H = 176, 132


def textured_base(seed=7):
    rng = random.Random(seed)
    grids = []
    for spacing, amp in ((11, 75.0), (5, 38.0)):
        gw, gh = W // spacing + 3, H // spacing + 3
        grids.append((spacing, amp,
                      [[rng.uniform(-1, 1) for _ in range(gw)]
                       for _ in range(gh)]))

    def sample(u, v):
        total = 128.0
        for spacing, amp, grid in grids:
            gx, gy = u / spacing, v / spacing
            x0, y0 = int(gx), int(gy)
            fx, fy = gx - x0, gy - y0
            sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
            top = grid[y0][x0] * (1 - sx) + grid[y0][x0 + 1] * sx
            bot = grid[y0 + 1][x0] * (1 - sx) + grid[y0 + 1][x0 + 1] * sx
            total += amp * (top * (1 - sy) + bot * sy)
        return total
    return [[sample(x, y) for x in range(W)] for y in range(H)]


def shift(dx, dy):
    return ((1.0, 0.0, dx), (0.0, 1.0, dy), (0.0, 0.0, 1.0))


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.time()
    base = textured_base()

    feats = detect_features(base, max_features=60, min_distance=9)
    moved = warp_frame(base, shift(3.4, -1.8))
    klt = klt_track(base, moved, feats)
    errs = [math.dist(pos, (f.x + 3.4, f.y - 1.8))
            for pos, f, ok in zip(klt.positions, feats, klt.status) if ok]
    klt_stats = {"detected": len(feats), **klt.summary(),
                 "mean_error_px": round(sum(errs) / len(errs), 4),
                 "max_error_px": round(max(errs), 4)}
    print("klt:", klt_stats)

    clip = [warp_frame(base, shift(1.6 * f, 0.9 * f)) for f in range(8)]
    tracks = auto_track(clip, max_features=40, min_distance=9)
    long_tracks = [t for t in tracks if t.tracked_count >= 7]
    print(f"auto_track: {len(tracks)} tracks, {len(long_tracks)} long")

    quad = [(45.0, 32.0), (125.0, 32.0), (125.0, 95.0), (45.0, 95.0)]
    frames, truth = [], []
    for f in range(9):
        h = ((1 + 0.008 * f, -0.012 * f, 2.2 * f),
             (0.006 * f, 1 - 0.004 * f, 1.1 * f),
             (0.00035 * f, -0.0002 * f, 1.0))
        frames.append(warp_frame(base, h))
        truth.append(warp_points(h, quad))
    planar = track_planar(frames, quad)
    corner_errs = [math.dist(g, w)
                   for got, want in zip(planar.corners, truth)
                   for g, w in zip(got, want)]
    planar_stats = {**planar.summary(),
                    "mean_corner_error_px":
                        round(sum(corner_errs) / len(corner_errs), 4),
                    "max_corner_error_px": round(max(corner_errs), 4)}
    print("planar:", planar_stats)

    rng = random.Random(2)
    src = [(rng.uniform(0, 160), rng.uniform(0, 120)) for _ in range(30)]
    h_true = ((1.05, -0.08, 12.0), (0.06, 0.97, -6.0),
              (0.0006, -0.0004, 1.0))
    dst = [(u + rng.gauss(0, 0.4), v + rng.gauss(0, 0.4))
           for u, v in warp_points(h_true, src)]
    dst[4], dst[11], dst[23] = (0, 0), (175, 130), (90, 5)
    est = estimate_homography(src, dst)
    print("homography ransac:", est.summary())

    shaky = []
    for f in range(25):
        dx = 0.7 * f + 3.0 * math.sin(f * 2.1)
        dy = 0.25 * f + 2.2 * math.cos(f * 1.7)
        shaky.append(warp_frame(base, shift(dx, dy)))
    stab = stabilize(shaky, smoothing_window=9, warp=True)
    print("stabilize:", stab.summary())

    report = {"klt": klt_stats,
              "auto_track": {"tracks": len(tracks),
                             "long_tracks": len(long_tracks)},
              "planar": planar_stats,
              "homography_ransac": est.summary(),
              "stabilize": stab.summary(),
              "seconds": round(time.time() - t0, 2)}
    (PROOF / "wave8_tracking.json").write_text(json.dumps(report, indent=2))

    from PIL import Image, ImageDraw
    scale = 2
    sheet = Image.new("RGB", (W * scale * 2, H * scale * 2), (16, 16, 20))
    draw = ImageDraw.Draw(sheet)

    def panel(frame, ox, oy):
        img = Image.frombytes(
            "L", (W, H),
            bytes(int(max(0, min(255, v))) for row in frame for v in row))
        sheet.paste(img.convert("RGB").resize((W * scale, H * scale)),
                    (ox, oy))

    def pt(p, ox, oy):
        return (ox + p[0] * scale, oy + p[1] * scale)

    panel(base, 0, 0)
    for f in feats:
        x, y = pt(f.position, 0, 0)
        draw.ellipse([x - 3, y - 3, x + 3, y + 3], outline=(80, 255, 120))
    draw.text((6, 4), f"detect_features: {len(feats)} corners",
              fill=(255, 255, 255))

    panel(frames[-1], W * scale, 0)
    draw.polygon([pt(p, W * scale, 0) for p in truth[-1]],
                 outline=(255, 200, 60), width=3)
    draw.polygon([pt(p, W * scale, 0) for p in planar.corners[-1]],
                 outline=(80, 255, 120), width=2)
    draw.text((W * scale + 6, 4),
              "planar: truth (amber) vs tracked (green)",
              fill=(255, 255, 255))

    panel(shaky[12], 0, H * scale)
    draw.text((6, H * scale + 4), "shaky frame 12", fill=(255, 255, 255))
    panel(stab.frames[12], W * scale, H * scale)
    draw.text((W * scale + 6, H * scale + 4),
              f"stabilized (jitter {stab.jitter_before:.2f} -> "
              f"{stab.jitter_after:.2f} px)", fill=(255, 255, 255))
    sheet.save(PROOF / "wave8_tracking.png")
    print("wrote proof/wave8_tracking.json/.png",
          f"in {report['seconds']}s")


if __name__ == "__main__":
    main()
