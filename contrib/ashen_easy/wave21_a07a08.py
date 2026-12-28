"""Wave21 A07 sub4-6 + A08 sub3-5: big curves, curve-driven scatter /
animation, imported SVG curve, F-curve bake.

New file only (freeze: no shared module edited).  Plain functions,
Z-up metres, inputs never mutated::

    from ashen_easy.wave21_a07a08 import (
        catmull_rom_sample, arc_length_resample, curve_tube_fast,
        scatter_along_curve, follow_curve_pose, import_svg_curve,
        parse_svg_path, bake_fcurve)

    pts, tan = catmull_rom_sample(control, segments=10_000)  # A07 sub4
    tube = curve_tube_fast(pts, radius=0.06, sides=8)        # IndexedMesh
    lamps = scatter_along_curve(pts, count=40, seed=7)       # A07 sub5
    pose = follow_curve_pose(pts, u=0.35)   # pos/tangent/yaw for anim
    swoosh = import_svg_curve("logo.svg", width=7.0)         # A07 sub6
    baked, report = bake_fcurve(fcurve, 1, 250)              # A08 sub3

Honest limits: Catmull-Rom through control points (not NURBS weights --
wave19_a07 has those); SVG import covers M/L/H/V/C/Q/Z absolute and
relative path commands (arcs/smooth shorthands raise with the fix);
bake samples every frame like Blender Bake Action with step=1 and
reports the worst half-frame error instead of claiming exactness.
"""
from __future__ import annotations

import math
import random
import re
from pathlib import Path

from .scene_graph import IndexedMesh

__all__ = [
    "Wave21Error", "catmull_rom_sample", "arc_length_resample",
    "curve_length", "curve_tube_fast", "scatter_along_curve",
    "follow_curve_pose", "parse_svg_path", "import_svg_curve",
    "bake_fcurve", "cheat_sheet",
]


class Wave21Error(ValueError):
    """A wave21 mistake with the fix written into the message."""


def _pts(points, what="points"):
    out = []
    for p in points:
        try:
            v = tuple(float(c) for c in p)
        except (TypeError, ValueError) as exc:
            raise Wave21Error(f"{what} must be (x, y, z) numbers, got {p!r}") from exc
        if len(v) == 2:
            v = (v[0], v[1], 0.0)
        if len(v) != 3 or not all(math.isfinite(c) for c in v):
            raise Wave21Error(f"{what} must be finite (x, y, z), got {p!r}")
        out.append(v)
    if len(out) < 2:
        raise Wave21Error(f"{what} needs at least 2 points, got {len(out)}")
    return out


def _count(value, name, lo):
    if isinstance(value, bool) or int(value) != value or int(value) < lo:
        raise Wave21Error(f"{name} must be a whole number >= {lo}, got {value!r}")
    return int(value)


def curve_length(points):
    pts = _pts(points)
    return sum(math.dist(pts[i + 1], pts[i]) for i in range(len(pts) - 1))


# ------------------------------------------------------------- A07 sub4
def catmull_rom_sample(control_points, segments=1000, closed=False):
    """Vectorised Catmull-Rom through control points.

    Returns (points, tangents) as lists of (x, y, z), ``segments + 1``
    long (closed: ``segments`` long, wrapping).  10,000 segments is
    the A07 sub4 scale leg; numpy does the whole curve in one pass.
    """
    import numpy as np
    ctrl = np.asarray(_pts(control_points, "control_points"), dtype="f8")
    segments = _count(segments, "segments", 1)
    n = len(ctrl)
    if closed:
        ext = np.vstack([ctrl[-1:], ctrl, ctrl[:2]])
        spans = n
    else:
        ext = np.vstack([ctrl[0] * 2 - ctrl[1], ctrl,
                         ctrl[-1] * 2 - ctrl[-2]])
        spans = n - 1
    # global parameter -> span index + local t, all segments at once
    g = np.linspace(0.0, spans, segments + 1)
    if closed:
        g = g[:-1]
    idx = np.minimum(g.astype(int), spans - 1)
    t = (g - idx)[:, None]
    p0, p1, p2, p3 = ext[idx], ext[idx + 1], ext[idx + 2], ext[idx + 3]
    t2, t3 = t * t, t * t * t
    pts = 0.5 * ((2 * p1) + (-p0 + p2) * t
                 + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
    tan = 0.5 * ((-p0 + p2) + 2 * (2 * p0 - 5 * p1 + 4 * p2 - p3) * t
                 + 3 * (-p0 + 3 * p1 - 3 * p2 + p3) * t2)
    ln = np.linalg.norm(tan, axis=1, keepdims=True)
    if float(ln.min()) < 1e-12:
        raise Wave21Error("curve has a cusp (zero tangent); spread the "
                          "control points or drop the duplicate")
    tan = tan / ln
    return ([tuple(float(c) for c in p) for p in pts],
            [tuple(float(c) for c in v) for v in tan])


def arc_length_resample(points, count):
    """``count`` points evenly spaced by arc length along a polyline."""
    import numpy as np
    pts = np.asarray(_pts(points), dtype="f8")
    count = _count(count, "count", 2)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg.sum())
    if total < 1e-12:
        raise Wave21Error("curve has zero length; spread the points")
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    want = np.linspace(0.0, total, count)
    idx = np.minimum(np.searchsorted(cum, want, side="right") - 1,
                     len(seg) - 1)
    frac = np.where(seg[idx] < 1e-14, 0.0,
                    (want - cum[idx]) / np.where(seg[idx] == 0, 1, seg[idx]))
    out = pts[idx] + (pts[idx + 1] - pts[idx]) * frac[:, None]
    return [tuple(float(c) for c in p) for p in out]


def curve_tube_fast(points, radius=0.06, sides=8, taper=(1.0, 1.0),
                    capped=True, name="curve-tube-10k"):
    """Sweep a round profile along sampled points (parallel transport).

    Built for the 10k-segment leg: frames propagate in one Python pass
    over plain floats, vertices/faces are flat lists.  Returns an
    IndexedMesh; ``taper`` is (start, end) radius scale.
    """
    pts = _pts(points)
    radius = float(radius)
    if not math.isfinite(radius) or radius <= 0:
        raise Wave21Error(f"radius must be > 0, got {radius!r}")
    sides = _count(sides, "sides", 3)
    t0, t1 = float(taper[0]), float(taper[1])
    if t0 <= 0 or t1 <= 0:
        raise Wave21Error(f"taper scales must be > 0, got {taper!r}")
    # tangents
    tan = []
    for i, p in enumerate(pts):
        a, b = pts[max(i - 1, 0)], pts[min(i + 1, len(pts) - 1)]
        d = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        ln = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
        if ln < 1e-12:
            raise Wave21Error(f"duplicate points at index {i}; resample first")
        tan.append((d[0] / ln, d[1] / ln, d[2] / ln))
    # seed normal: axis least aligned with first tangent
    seed = min(((1, 0, 0), (0, 1, 0), (0, 0, 1)),
               key=lambda ax: abs(sum(ax[k] * tan[0][k] for k in range(3))))
    d = sum(seed[k] * tan[0][k] for k in range(3))
    nor = tuple(seed[k] - d * tan[0][k] for k in range(3))
    ln = math.sqrt(sum(c * c for c in nor))
    nor = tuple(c / ln for c in nor)
    ring = [(math.cos(math.tau * j / sides), math.sin(math.tau * j / sides))
            for j in range(sides)]
    verts, faces = [], []
    last = len(pts) - 1
    for i, (p, tv) in enumerate(zip(pts, tan)):
        # parallel transport: project previous normal off the tangent
        d = sum(nor[k] * tv[k] for k in range(3))
        nx, ny, nz = nor[0] - d * tv[0], nor[1] - d * tv[1], nor[2] - d * tv[2]
        ln = math.sqrt(nx * nx + ny * ny + nz * nz)
        if ln < 1e-9:                      # tangent flipped; reseed
            seed = min(((1, 0, 0), (0, 1, 0), (0, 0, 1)),
                       key=lambda ax: abs(sum(ax[k] * tv[k] for k in range(3))))
            d = sum(seed[k] * tv[k] for k in range(3))
            nx, ny, nz = (seed[0] - d * tv[0], seed[1] - d * tv[1],
                          seed[2] - d * tv[2])
            ln = math.sqrt(nx * nx + ny * ny + nz * nz)
        nor = (nx / ln, ny / ln, nz / ln)
        bin_ = (tv[1] * nor[2] - tv[2] * nor[1],
                tv[2] * nor[0] - tv[0] * nor[2],
                tv[0] * nor[1] - tv[1] * nor[0])
        r = radius * (t0 + (t1 - t0) * (i / last if last else 0.0))
        for cu, cv in ring:
            verts.append((p[0] + r * (cu * nor[0] + cv * bin_[0]),
                          p[1] + r * (cu * nor[1] + cv * bin_[1]),
                          p[2] + r * (cu * nor[2] + cv * bin_[2])))
        if i:
            base, prev = i * sides, (i - 1) * sides
            for j in range(sides):
                j2 = (j + 1) % sides
                faces.append((prev + j, prev + j2, base + j2, base + j))
    if capped:
        faces.append(tuple(reversed(range(sides))))
        base = last * sides
        faces.append(tuple(range(base, base + sides)))
    return IndexedMesh(name, verts, faces)


# ------------------------------------------------------------- A07 sub5
def follow_curve_pose(points, u):
    """Pose at arc-length fraction ``u``: pos, tangent, yaw/pitch deg."""
    pts = _pts(points)
    u = float(u)
    if not math.isfinite(u):
        raise Wave21Error(f"u must be finite, got {u!r}")
    u = min(1.0, max(0.0, u))
    even = arc_length_resample(pts, 257)
    f = u * (len(even) - 1)
    i = min(int(f), len(even) - 2)
    fr = f - i
    pos = tuple(even[i][k] + (even[i + 1][k] - even[i][k]) * fr
                for k in range(3))
    d = tuple(even[i + 1][k] - even[i][k] for k in range(3))
    ln = math.sqrt(sum(c * c for c in d)) or 1.0
    tan = tuple(c / ln for c in d)
    return {"position": pos, "tangent": tan,
            "yaw_deg": math.degrees(math.atan2(tan[1], tan[0])),
            "pitch_deg": math.degrees(math.asin(max(-1.0, min(1.0, tan[2])))),
            "u": u}


def scatter_along_curve(points, count=40, seed=7, lateral_jitter=0.0,
                        scale_range=(0.8, 1.25), end_margin=0.02):
    """Deterministic placements spaced by arc length along a curve.

    Each placement: position (offset sideways by seeded jitter),
    yaw_deg facing along the tangent, scale, u.  Same seed -> same
    scatter, like a seeded Geometry Nodes distribute-on-curve.
    """
    pts = _pts(points)
    count = _count(count, "count", 1)
    lo_s, hi_s = float(scale_range[0]), float(scale_range[1])
    if lo_s <= 0 or hi_s < lo_s:
        raise Wave21Error(f"scale_range must be 0 < low <= high, got {scale_range!r}")
    rng = random.Random(seed)
    out = []
    for i in range(count):
        u = end_margin + (1 - 2 * end_margin) * (
            i / (count - 1) if count > 1 else 0.5)
        pose = follow_curve_pose(pts, u)
        tan = pose["tangent"]
        side = (-tan[1], tan[0], 0.0)
        ln = math.hypot(side[0], side[1]) or 1.0
        off = rng.uniform(-lateral_jitter, lateral_jitter)
        pos = tuple(pose["position"][k] + side[k] / ln * off for k in range(3))
        out.append({"position": pos, "yaw_deg": pose["yaw_deg"],
                    "pitch_deg": pose["pitch_deg"],
                    "scale": rng.uniform(lo_s, hi_s), "u": u,
                    "tangent": tan})
    return out


# ------------------------------------------------------------- A07 sub6
_TOKEN = re.compile(r"([MLHVCQZmlhvcqz])|(-?\d*\.?\d+(?:[eE][-+]?\d+)?)")


def parse_svg_path(d, curve_steps=24):
    """SVG path data -> polyline [(x, y), ...] (M/L/H/V/C/Q/Z, abs+rel)."""
    tokens = [(m.group(1), m.group(2)) for m in _TOKEN.finditer(d)]
    leftover = _TOKEN.sub("", d).strip(" ,")
    if leftover:
        raise Wave21Error(
            f"unsupported SVG path content {leftover[:24]!r}; supported "
            "commands are M/L/H/V/C/Q/Z (convert arcs A and smooth S/T "
            "to C/Q in your editor first)")
    nums = []
    cmds = []
    for cmd, num in tokens:
        if cmd:
            cmds.append((cmd, len(nums)))
        else:
            nums.append(float(num))
    if not cmds or cmds[0][0] not in "Mm":
        raise Wave21Error("SVG path must start with M (moveto)")
    pts, cur, start = [], (0.0, 0.0), None
    for ci, (cmd, at) in enumerate(cmds):
        end = cmds[ci + 1][1] if ci + 1 < len(cmds) else len(nums)
        args = nums[at:end]
        rel = cmd.islower()
        op = cmd.upper()

        def take(k, args=args):
            if len(args) < k or len(args) % k:
                raise Wave21Error(
                    f"SVG {cmd} needs groups of {k} numbers, got {len(args)}")
            return [args[i:i + k] for i in range(0, len(args), k)]

        if op == "Z":
            if start is not None and pts and pts[-1] != start:
                pts.append(start)
            cur = start or cur
        elif op == "M":
            for j, (x, y) in enumerate(take(2)):
                cur = (cur[0] + x, cur[1] + y) if rel and (pts or j) else (x, y)
                if j == 0:
                    start = cur
                pts.append(cur)
        elif op == "L":
            for x, y in take(2):
                cur = (cur[0] + x, cur[1] + y) if rel else (x, y)
                pts.append(cur)
        elif op == "H":
            for (x,) in take(1):
                cur = (cur[0] + x, cur[1]) if rel else (x, cur[1])
                pts.append(cur)
        elif op == "V":
            for (y,) in take(1):
                cur = (cur[0], cur[1] + y) if rel else (cur[0], y)
                pts.append(cur)
        elif op in ("C", "Q"):
            k = 6 if op == "C" else 4
            for g in take(k):
                if rel:
                    g = [g[i] + cur[i % 2] for i in range(k)]
                p0 = cur
                for s in range(1, curve_steps + 1):
                    t = s / curve_steps
                    if op == "C":
                        mt = 1 - t
                        x = (mt ** 3 * p0[0] + 3 * mt * mt * t * g[0]
                             + 3 * mt * t * t * g[2] + t ** 3 * g[4])
                        y = (mt ** 3 * p0[1] + 3 * mt * mt * t * g[1]
                             + 3 * mt * t * t * g[3] + t ** 3 * g[5])
                    else:
                        mt = 1 - t
                        x = mt * mt * p0[0] + 2 * mt * t * g[0] + t * t * g[2]
                        y = mt * mt * p0[1] + 2 * mt * t * g[1] + t * t * g[3]
                    pts.append((x, y))
                cur = pts[-1]
    if len(pts) < 2:
        raise Wave21Error("SVG path produced fewer than 2 points")
    return pts


def import_svg_curve(path, width=7.0, at=(0.0, 0.0, 0.0), which="longest"):
    """Import an SVG file's path as a 3D curve (x right, z up).

    The chosen path (longest by point count, or index int) is scaled
    to ``width`` metres, centred on ``at``; SVG y-down becomes z-up.
    Returns (points, info) with the source path count for the record.
    """
    p = Path(path)
    if not p.is_file():
        raise Wave21Error(f"SVG file not found: {path}; pass a real .svg path")
    text = p.read_text(encoding="utf-8", errors="replace")
    ds = re.findall(r'<path[^>]*\bd="([^"]+)"', text)
    if not ds:
        raise Wave21Error(f"no <path d=...> in {p.name}; export curves as paths")
    parsed, skipped = [], 0
    for d in ds:
        try:
            parsed.append(parse_svg_path(d))
        except Wave21Error:
            skipped += 1
    if not parsed:
        raise Wave21Error(f"no supported path in {p.name} ({skipped} skipped)")
    if which == "longest":
        chosen = max(parsed, key=len)
    else:
        chosen = parsed[int(which)]
    xs = [q[0] for q in chosen]
    ys = [q[1] for q in chosen]
    span = max(max(xs) - min(xs), 1e-9)
    scale = float(width) / span
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    pts = [(at[0] + (x - cx) * scale, at[1], at[2] + (cy - y) * scale)
           for x, y in chosen]
    info = {"file": str(p), "paths_in_file": len(ds),
            "paths_parsed": len(parsed), "paths_skipped": skipped,
            "chosen_points": len(chosen), "width_m": float(width),
            "height_m": (max(ys) - min(ys)) * scale}
    return pts, info


# ------------------------------------------------------------- A08 sub3
def bake_fcurve(fcurve, frame_start, frame_end, step=1):
    """Bake an F-curve (modifiers included) to per-frame keys.

    Blender Bake Action for one channel: returns (baked FCurve with
    no modifiers, report).  Report carries the worst error at
    half-frame probes, so the bake quality is measured, not claimed.
    """
    from .animation import FCurve
    step = _count(step, "step", 1)
    a, b = float(frame_start), float(frame_end)
    if not (math.isfinite(a) and math.isfinite(b)) or b <= a:
        raise Wave21Error(f"bake range must satisfy start < end, got {a}..{b}")
    frames = []
    f = a
    while f <= b + 1e-9:
        frames.append(round(f, 9))
        f += step
    if frames[-1] < b:
        frames.append(b)
    baked = FCurve(fcurve.data_path, fcurve.array_index)
    for fr in frames:
        baked.insert(fr, fcurve.evaluate(fr), interpolation="linear")
    probes = [a + (b - a) * i / 200 + step / 2 for i in range(200)]
    worst = max(abs(baked.evaluate(x) - fcurve.evaluate(x))
                for x in probes if x <= b)
    at_keys = max(abs(baked.evaluate(fr) - fcurve.evaluate(fr))
                  for fr in frames)
    report = {"keys": len(frames), "frame_start": a, "frame_end": b,
              "step": step, "max_error_at_keys": at_keys,
              "max_error_half_frame": worst,
              "modifiers_baked": len(getattr(fcurve, "modifiers", []) or [])}
    return baked, report


def cheat_sheet():
    return (
        "wave21_a07a08 -- big curves / curve scatter+anim / SVG / bake\n"
        "  catmull_rom_sample(ctrl, segments=10000) -> (points, tangents)\n"
        "  curve_tube_fast(points, radius=.06, sides=8, taper=(1,.4))\n"
        "  scatter_along_curve(points, count=40, seed=7, lateral_jitter=.3)\n"
        "  follow_curve_pose(points, u=.35)  # position/tangent/yaw/pitch\n"
        "  import_svg_curve('logo.svg', width=7)  parse_svg_path(d)\n"
        "  bake_fcurve(fcurve, 1, 250) -> (baked, report)  # A08 sub3\n"
        "  arc_length_resample(points, count)  curve_length(points)\n"
    )
