"""Marker tracking, camera solve and mocap import for Ashen (Z-up).

Pure Python, stdlib only -- the Blender Movie Clip / mocap workflow, as data::

    from tracking import (Intrinsics, track_markers, solve_camera,
                          triangulate, load_bvh)

    # 1. track 2D markers through grayscale frames (rows of numbers, or
    #    flat bytes with frame_size=(w, h))
    tracks = track_markers(frames, {"nose": (160.0, 90.0)}, search_radius=12)
    uv = tracks["nose"].positions[10]          # (x, y) px or None if lost

    # 2. solve a camera from known 3D points + their 2D markers
    cam = solve_camera(points3d, points2d,
                       Intrinsics(fx=600, fy=600, cx=320, cy=180),
                       ransac=True)
    print(cam.position, cam.rmse_px, cam.inliers)   # metres, px, count

    # 3. mocap: BVH hierarchy + motion, FK world positions, Z-up metres
    clip = load_bvh("walk.bvh")                # cm/Y-up auto-converted
    print(clip.joint_positions(0)["Hips"], clip.fps)

Conventions
-----------
* World: metres, Z-up, right-handed (Ashen Core).  Camera: x right,
  y down, z forward; ``rotation`` maps world -> camera, ``position`` is
  the camera centre in world, ``t = -R @ position``.
* Image coordinates are pixels, origin top-left, x right, y down.

Wave 8 adds automatic Shi-Tomasi feature detection, pyramidal KLT
optical flow (``detect_features`` / ``klt_track`` / ``auto_track``),
homography planar tracking (``track_planar``) and similarity-transform
stabilization (``stabilize``).

Matchmove from tracks alone (no known 3D): ``reconstruct(tracks, K)``
bootstraps two views via the essential matrix, registers the rest by PnP
and bundle-adjusts with a sparse LM (Schur complement, analytic Jacobian)
that can jointly refine focal / principal point / k1,k2,p1,p2.  Plus
``solve_tripod`` (rotation-only), ``solve_object`` (rigid object, known
markers), ``set_scale`` / ``orient_reconstruction`` (Blender Set Scale /
Floor / Axis), COLMAP export, and plane-sweep ``depth_from_views``.

Honest limits: no SLAM / loop closure / rolling shutter; distortion is
Brown-Conrady k1,k2,p1,p2 (no k3-k6, division or fisheye model);
reconstruction needs camera translation with parallax (tripod shots use
solve_tripod) and a mostly-static scene; scale is unobservable until
set_scale.  Camera solve from known points needs >=6 (>=4 coplanar).
Mocap: BVH + TRC + marker CSV; no C3D/FBX binary mocap.
"""
from __future__ import annotations

import csv
import io
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "Intrinsics", "CameraPose", "CameraSolve", "MarkerTrack", "TrackPoint",
    "MocapJoint", "MocapClip", "MarkerSet",
    "make_camera_pose", "look_at_rotation", "project_points",
    "undistort_points", "distort_points", "reprojection_errors",
    "solve_camera", "solve_planar_camera", "solve_camera_sequence",
    "triangulate", "bundle_adjust", "fit_plane", "ground_align",
    "track_markers", "track_template", "clean_track", "smooth_track",
    "interpolate_gaps", "load_bvh", "write_bvh", "load_trc",
    "load_marker_csv", "mocap_to_armature", "retarget_to_armature",
    "Feature", "KLTResult", "TransformResult", "PlanarTrack",
    "StabilizationResult", "detect_features", "klt_track", "auto_track",
    "warp_points", "warp_frame", "estimate_homography", "estimate_affine",
    "estimate_similarity", "track_planar", "smooth_trajectory",
    "stabilize", "cheat_sheet",
    "RelativePose", "Reconstruction", "BundleResult", "TripodSolve",
    "ObjectPose", "DepthMap",
    "estimate_essential", "decompose_essential", "recover_relative_pose",
    "align_similarity", "intrinsics_from_focal_mm",
    "bundle_adjust_sparse", "track_errors", "select_keyframes",
    "reconstruct", "apply_similarity", "set_scale", "orient_reconstruction",
    "solve_tripod", "solve_object", "solved_camera_keyframes",
    "camera_animation_tracks", "export_colmap", "depth_from_views",
    "join_tracks", "cleanup_tracks", "track_stats",
]

_EPS = 1e-12


# ------------------------------------------------------------------ helpers
def _finite(v, name):
    v = float(v)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


def _vec(v, n, name):
    try:
        out = tuple(_finite(x, name) for x in v)
    except TypeError as exc:
        raise ValueError(f"{name} must be {n} numbers, got {v!r}") from exc
    if len(out) != n:
        raise ValueError(f"{name} must be {n} numbers, got {v!r}")
    return out


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _scale(a, s):
    return tuple(x * s for x in a)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a, name="vector"):
    n = _norm(a)
    if n < _EPS:
        raise ValueError(f"{name} must be non-zero")
    return _scale(a, 1.0 / n)


def _mat_vec(m, v):
    return tuple(_dot(row, v) for row in m)


def _mat_mul(a, b):
    bt = list(zip(*b))
    return tuple(tuple(_dot(row, col) for col in bt) for row in a)


def _transpose(m):
    return tuple(tuple(col) for col in zip(*m))


def _det3(m):
    return _dot(m[0], _cross(m[1], m[2]))


def _inv3(m):
    d = _det3(m)
    if abs(d) < _EPS:
        raise ValueError("singular 3x3 matrix")
    # rows of inverse = cross products of columns / det
    c = _transpose(m)
    return tuple(_scale(_cross(c[(i + 1) % 3], c[(i + 2) % 3]), 1.0 / d)
                 for i in range(3))


def _solve_linear(a, b):
    """Gaussian elimination with partial pivoting. a: n x n, b: n."""
    n = len(b)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-14:
            raise ValueError("singular linear system")
        m[col], m[piv] = m[piv], m[col]
        inv = 1.0 / m[col][col]
        for r in range(n):
            if r != col and m[r][col]:
                f = m[r][col] * inv
                for c in range(col, n + 1):
                    m[r][c] -= f * m[col][c]
    return [m[i][n] / m[i][i] for i in range(n)]


def _jacobi_eigen(a_in):
    """Eigen-decomposition of a symmetric matrix (cyclic Jacobi).

    Returns (eigenvalues, eigenvectors-as-columns list of tuples)."""
    n = len(a_in)
    a = [list(row) for row in a_in]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(100):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n)
                            for j in range(n) if i != j))
        if off < 1e-13:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-15:
                    continue
                theta = 0.5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p]) \
                    if abs(a[q][q] - a[p][p]) > _EPS else math.pi / 4
                c, s = math.cos(theta), math.sin(theta)
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    vals = [a[i][i] for i in range(n)]
    vecs = [tuple(v[row][i] for row in range(n)) for i in range(n)]
    return vals, vecs


def _smallest_eigenvector(rows, dim):
    """Null-space vector of a (possibly tall) matrix via A^T A."""
    ata = [[0.0] * dim for _ in range(dim)]
    for row in rows:
        for i in range(dim):
            ri = row[i]
            if ri:
                ai = ata[i]
                for j in range(dim):
                    ai[j] += ri * row[j]
    vals, vecs = _jacobi_eigen(ata)
    return vecs[min(range(dim), key=lambda i: vals[i])]


def _orthogonalize(m):
    """Nearest rotation matrix (polar factor, Newton iteration)."""
    r = [list(row) for row in m]
    for _ in range(50):
        inv_t = _transpose(_inv3(tuple(tuple(row) for row in r)))
        nxt = [[0.5 * (r[i][j] + inv_t[i][j]) for j in range(3)]
               for i in range(3)]
        delta = max(abs(nxt[i][j] - r[i][j]) for i in range(3)
                    for j in range(3))
        r = nxt
        if delta < 1e-13:
            break
    return tuple(tuple(row) for row in r)


def _rodrigues(rvec):
    theta = _norm(rvec)
    if theta < 1e-14:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    x, y, z = _scale(rvec, 1.0 / theta)
    c, s, ic = math.cos(theta), math.sin(theta), 1 - math.cos(theta)
    return (
        (c + x * x * ic, x * y * ic - z * s, x * z * ic + y * s),
        (y * x * ic + z * s, c + y * y * ic, y * z * ic - x * s),
        (z * x * ic - y * s, z * y * ic + x * s, c + z * z * ic),
    )


def _rotation_to_rvec(r):
    cos_t = max(-1.0, min(1.0, (r[0][0] + r[1][1] + r[2][2] - 1) / 2))
    theta = math.acos(cos_t)
    if theta < 1e-9:
        return (0.0, 0.0, 0.0)
    if math.pi - theta < 1e-6:  # near 180 deg: axis from diagonal
        axis = [math.sqrt(max(0.0, (r[i][i] + 1) / 2)) for i in range(3)]
        # signs from off-diagonals
        if r[0][1] < 0:
            axis[1] = -axis[1]
        if r[0][2] < 0:
            axis[2] = -axis[2]
        return _scale(_unit(tuple(axis)), theta)
    s = 2 * math.sin(theta)
    axis = ((r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s)
    return _scale(axis, theta)


def _quat_from_matrix(r):
    tr = r[0][0] + r[1][1] + r[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1) * 2
        q = (s / 4, (r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s,
             (r[1][0] - r[0][1]) / s)
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = math.sqrt(1 + r[0][0] - r[1][1] - r[2][2]) * 2
        q = ((r[2][1] - r[1][2]) / s, s / 4, (r[0][1] + r[1][0]) / s,
             (r[0][2] + r[2][0]) / s)
    elif r[1][1] > r[2][2]:
        s = math.sqrt(1 + r[1][1] - r[0][0] - r[2][2]) * 2
        q = ((r[0][2] - r[2][0]) / s, (r[0][1] + r[1][0]) / s, s / 4,
             (r[1][2] + r[2][1]) / s)
    else:
        s = math.sqrt(1 + r[2][2] - r[0][0] - r[1][1]) * 2
        q = ((r[1][0] - r[0][1]) / s, (r[0][2] + r[2][0]) / s,
             (r[1][2] + r[2][1]) / s, s / 4)
    return _unit(q) if _norm(q) else (1.0, 0.0, 0.0, 0.0)


# ------------------------------------------------------------------- camera
@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics in pixels; Brown-Conrady distortion: radial
    k1, k2 plus tangential p1, p2 (all optional, default 0)."""
    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 0
    height: int = 0
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0

    def __post_init__(self):
        for name in ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"):
            _finite(getattr(self, name), name)
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("fx/fy must be positive")

    @classmethod
    def from_fov(cls, width, height, fov_degrees, horizontal=True):
        f = (width if horizontal else height) / (
            2 * math.tan(math.radians(fov_degrees) / 2))
        return cls(f, f, width / 2, height / 2, int(width), int(height))

    @property
    def matrix(self):
        return ((self.fx, 0.0, self.cx), (0.0, self.fy, self.cy),
                (0.0, 0.0, 1.0))

    @property
    def fov_degrees(self):
        w = self.width or 2 * self.cx
        return math.degrees(2 * math.atan(w / (2 * self.fx)))


@dataclass(frozen=True)
class CameraPose:
    """Camera centre + world->camera rotation + intrinsics."""
    position: tuple
    rotation: tuple           # 3x3, world -> camera
    intrinsics: Intrinsics = None

    @property
    def t(self):
        return _scale(_mat_vec(self.rotation, self.position), -1.0)

    @property
    def forward(self):
        """World-space viewing direction (camera +z in world)."""
        return self.rotation[2]

    @property
    def quaternion(self):
        """(w, x, y, z) of the world->camera rotation."""
        return _quat_from_matrix(self.rotation)

    def to_camera(self, point):
        return _add(_mat_vec(self.rotation, _vec(point, 3, "point")), self.t)

    def project(self, point, intrinsics=None):
        k = intrinsics or self.intrinsics
        if k is None:
            raise ValueError("project needs intrinsics")
        return project_points([point], self, k)[0]


def look_at_rotation(position, target, up=(0.0, 0.0, 1.0)):
    """World->camera rotation looking from position toward target."""
    pos, tgt, up = (_vec(position, 3, "position"), _vec(target, 3, "target"),
                    _vec(up, 3, "up"))
    fwd = _unit(_sub(tgt, pos), "target-position")
    right = _cross(fwd, up)
    if _norm(right) < 1e-9:            # looking straight up/down
        right = _cross(fwd, (0.0, 1.0, 0.0))
    right = _unit(right)
    down = _cross(fwd, right)
    return (right, down, fwd)


def make_camera_pose(position, target, intrinsics=None, up=(0.0, 0.0, 1.0)):
    pos = _vec(position, 3, "position")
    return CameraPose(pos, look_at_rotation(pos, target, up), intrinsics)


def distort_points(points2d, intrinsics):
    """Apply k1/k2 + p1/p2 distortion to undistorted pixel points."""
    k = intrinsics
    out = []
    for p in points2d:
        u, v = _vec(p, 2, "point2d")
        x, y = (u - k.cx) / k.fx, (v - k.cy) / k.fy
        xd, yd = _distort_normalized(x, y, k)
        out.append((k.cx + k.fx * xd, k.cy + k.fy * yd))
    return out


def _distort_normalized(x, y, k):
    """Normalized (x, y) -> distorted normalized (xd, yd), Brown-Conrady."""
    r2 = x * x + y * y
    s = 1 + k.k1 * r2 + k.k2 * r2 * r2
    xd = x * s + 2 * k.p1 * x * y + k.p2 * (r2 + 2 * x * x)
    yd = y * s + k.p1 * (r2 + 2 * y * y) + 2 * k.p2 * x * y
    return xd, yd


def undistort_points(points2d, intrinsics, iterations=20):
    """Remove k1/k2 + p1/p2 distortion (fixed-point iteration)."""
    k = intrinsics
    if not (k.k1 or k.k2 or k.p1 or k.p2):
        return [_vec(p, 2, "point2d") for p in points2d]
    out = []
    for p in points2d:
        u, v = _vec(p, 2, "point2d")
        xd, yd = (u - k.cx) / k.fx, (v - k.cy) / k.fy
        x, y = xd, yd
        for _ in range(iterations):
            r2 = x * x + y * y
            s = 1 + k.k1 * r2 + k.k2 * r2 * r2
            if abs(s) < _EPS:
                break
            tx = 2 * k.p1 * x * y + k.p2 * (r2 + 2 * x * x)
            ty = k.p1 * (r2 + 2 * y * y) + 2 * k.p2 * x * y
            x, y = (xd - tx) / s, (yd - ty) / s
        out.append((k.cx + k.fx * x, k.cy + k.fy * y))
    return out


def project_points(points3d, pose, intrinsics=None):
    """Project world points to pixels.  Points behind the camera -> None."""
    k = intrinsics or pose.intrinsics
    if k is None:
        raise ValueError("project_points needs intrinsics")
    raw, keep = [], []
    for p in points3d:
        c = pose.to_camera(p)
        if c[2] <= _EPS:
            raw.append(None)
        else:
            raw.append((k.cx + k.fx * c[0] / c[2],
                        k.cy + k.fy * c[1] / c[2]))
            keep.append(len(raw) - 1)
    if k.k1 or k.k2 or k.p1 or k.p2:
        fixed = distort_points([raw[i] for i in keep], k)
        for i, uv in zip(keep, fixed):
            raw[i] = uv
    return raw


def reprojection_errors(points3d, points2d, pose, intrinsics=None):
    """Per-point pixel error (inf when behind the camera)."""
    proj = project_points(points3d, pose, intrinsics)
    return [math.inf if uv is None else math.dist(uv, _vec(p, 2, "point2d"))
            for uv, p in zip(proj, points2d)]


@dataclass
class CameraSolve:
    """Result of solve_camera: pose + honest fit statistics."""
    pose: CameraPose
    intrinsics: Intrinsics
    rmse_px: float
    max_error_px: float
    errors_px: list = field(default_factory=list)
    inliers: list = field(default_factory=list)   # indices used in final fit
    method: str = "dlt+lm"
    iterations: int = 0

    @property
    def position(self):
        return self.pose.position

    @property
    def rotation(self):
        return self.pose.rotation

    def summary(self):
        return {"position": [round(v, 4) for v in self.position],
                "rmse_px": round(self.rmse_px, 4),
                "max_error_px": round(self.max_error_px, 4),
                "inliers": len(self.inliers), "method": self.method,
                "fx": round(self.intrinsics.fx, 2),
                "fy": round(self.intrinsics.fy, 2)}


# ------------------------------------------------------------- camera solve
def _normalizer(points, dim):
    """Similarity transform: centroid to origin, mean distance sqrt(dim)."""
    n = len(points)
    cen = tuple(sum(p[i] for p in points) / n for i in range(dim))
    mean_d = sum(_norm(_sub(p, cen)) for p in points) / n
    if mean_d < _EPS:
        raise ValueError("points are degenerate (all identical)")
    s = math.sqrt(dim) / mean_d
    t = [[0.0] * (dim + 1) for _ in range(dim + 1)]
    for i in range(dim):
        t[i][i] = s
        t[i][dim] = -s * cen[i]
    t[dim][dim] = 1.0
    inv = [[0.0] * (dim + 1) for _ in range(dim + 1)]
    for i in range(dim):
        inv[i][i] = 1.0 / s
        inv[i][dim] = cen[i]
    inv[dim][dim] = 1.0
    normed = [tuple(s * (p[i] - cen[i]) for i in range(dim)) for p in points]
    return normed, t, inv


def _mat_mul_rect(a, b):
    bt = list(zip(*b))
    return [[_dot(row, col) for col in bt] for row in a]


def _dlt_projection(points3d, points2d):
    """Full 3x4 projection matrix P (up to scale) by normalized DLT."""
    p3, t3, _ = _normalizer(points3d, 3)
    p2, _, t2_inv = _normalizer(points2d, 2)
    rows = []
    for (x, y, z), (u, v) in zip(p3, p2):
        rows.append([0, 0, 0, 0, -x, -y, -z, -1, v * x, v * y, v * z, v])
        rows.append([x, y, z, 1, 0, 0, 0, 0, -u * x, -u * y, -u * z, -u])
    h = _smallest_eigenvector(rows, 12)
    p_hat = [list(h[0:4]), list(h[4:8]), list(h[8:12])]
    return _mat_mul_rect(_mat_mul_rect(t2_inv, p_hat), t3)


def _pose_from_projection(p, points3d, intrinsics):
    """Split P into (pose, intrinsics).  Known K: orthogonalize; unknown
    K: RQ decomposition (skew is folded into fx/fy -- see module limits)."""
    left = tuple(tuple(row[:3]) for row in p)
    p4 = tuple(row[3] for row in p)
    if intrinsics is not None:
        k_inv = _inv3(intrinsics.matrix)
        m = _mat_mul(k_inv, left)
        q = _mat_vec(k_inv, p4)
        scale = sum(_norm(row) for row in m) / 3
        if scale < _EPS:
            raise ValueError("degenerate camera solve")
        best = None
        for sign in (1.0, -1.0):
            r = _orthogonalize(_scale_matrix(m, sign / scale))
            if _det3(r) < 0:
                continue
            t = _scale(q, sign / scale)
            front = sum(1 for pt in points3d
                        if _add(_mat_vec(r, pt), t)[2] > 0)
            if best is None or front > best[0]:
                best = (front, r, t)
        if best is None:
            raise ValueError("camera solve produced a reflection")
        _, r, t = best
        k = intrinsics
    else:
        # RQ via QR of the flipped transpose: M = K R
        flip = ((0, 0, 1), (0, 1, 0), (1, 0, 0))
        a = _mat_mul(_mat_mul(flip, _transpose(left)), flip)
        # Gram-Schmidt QR of a
        cols = [tuple(a[row][j] for row in range(3)) for j in range(3)]
        qs, r_qr = [], [[0.0] * 3 for _ in range(3)]
        for j in range(3):
            vec = list(cols[j])
            for i in range(j):
                r_qr[i][j] = _dot(qs[i], cols[j])
                vec = [vec[d] - r_qr[i][j] * qs[i][d] for d in range(3)]
            r_qr[j][j] = _norm(vec)
            if r_qr[j][j] < _EPS:
                raise ValueError("degenerate camera solve")
            qs.append(_scale(tuple(vec), 1.0 / r_qr[j][j]))
        q_mat = tuple(tuple(qs[j][i] for j in range(3)) for i in range(3))
        k_mat = _mat_mul(_mat_mul(flip, _transpose(
            tuple(tuple(row) for row in r_qr))), flip)
        r = _mat_mul(_mat_mul(flip, _transpose(q_mat)), flip)
        # force positive focal lengths
        for i in range(3):
            if k_mat[i][i] < 0:
                k_mat = tuple(tuple(-v if row == i else v
                                    for v in k_mat[row]) for row in range(3))
                r = tuple(tuple(-v if col == i else v
                                for col, v in enumerate(r[row]))
                          for row in range(3))
        alpha = k_mat[2][2]
        if abs(alpha) < _EPS:
            raise ValueError("degenerate camera solve")
        k_norm = _scale_matrix(k_mat, 1.0 / alpha)
        r = _orthogonalize(r)
        if _det3(r) < 0:
            raise ValueError("camera solve produced a reflection")
        t = _scale(_mat_vec(_inv3(k_norm), p4), 1.0 / alpha)
        k = Intrinsics(k_norm[0][0], k_norm[1][1], k_norm[0][2],
                       k_norm[1][2])
        front = sum(1 for pt in points3d if _add(_mat_vec(r, pt), t)[2] > 0)
        if front < len(points3d) / 2:   # P sign flipped
            t = _scale(t, -1.0)
            r = _orthogonalize(_scale_matrix(r, -1.0)) \
                if _det3(_scale_matrix(r, -1.0)) > 0 else r
    position = _scale(_mat_vec(_transpose(r), t), -1.0)
    return CameraPose(position, r, k), k


def _scale_matrix(m, s):
    return tuple(tuple(v * s for v in row) for row in m)


def _no_dist(k):
    return Intrinsics(k.fx, k.fy, k.cx, k.cy, k.width, k.height) \
        if (k.k1 or k.k2 or k.p1 or k.p2) else k


def _lm_refine(points3d, points2d, pose, intrinsics, refine_focal=False,
               robust_px=4.0, iterations=60):
    """Levenberg-Marquardt on (rvec, t[, log fx, log fy]), Huber-weighted,
    numeric Jacobian.  Observations must already be undistorted.
    Returns (pose, intrinsics, rmse, iterations_run)."""
    rvec = list(_rotation_to_rvec(pose.rotation))
    t = list(pose.t)
    params = rvec + t + ([math.log(intrinsics.fx), math.log(intrinsics.fy)]
                         if refine_focal else [])

    def residuals(par):
        r = _rodrigues(tuple(par[:3]))
        k = _no_dist(intrinsics)
        if refine_focal:
            k = Intrinsics(math.exp(par[6]), math.exp(par[7]), k.cx, k.cy,
                           k.width, k.height)
        pos = _scale(_mat_vec(_transpose(r), tuple(par[3:6])), -1.0)
        proj = project_points(points3d, CameraPose(pos, r, k), k)
        out = []
        for uv, obs in zip(proj, points2d):
            if uv is None:
                out += [1e4, 1e4]
            else:
                out += [uv[0] - obs[0], uv[1] - obs[1]]
        return out

    def cost(res):
        total = 0.0
        for i in range(0, len(res), 2):
            e = math.hypot(res[i], res[i + 1])
            total += e * e if e <= robust_px else \
                2 * robust_px * e - robust_px ** 2
        return total

    res = residuals(params)
    cur = cost(res)
    lam, run = 1e-3, 0
    for run in range(1, iterations + 1):
        # weights + Jacobian
        weights = []
        for i in range(0, len(res), 2):
            e = math.hypot(res[i], res[i + 1])
            w = 1.0 if e <= robust_px or e < _EPS else math.sqrt(robust_px / e)
            weights += [w, w]
        jac = []
        for j in range(len(params)):
            step = 1e-6 * max(1.0, abs(params[j]))
            trial = list(params)
            trial[j] += step
            r2 = residuals(trial)
            jac.append([(r2[i] - res[i]) / step for i in range(len(res))])
        n = len(params)
        ata = [[sum(weights[i] ** 2 * jac[a][i] * jac[b][i]
                    for i in range(len(res))) for b in range(n)]
               for a in range(n)]
        atb = [-sum(weights[i] ** 2 * jac[a][i] * res[i]
                    for i in range(len(res))) for a in range(n)]
        improved = False
        for _ in range(30):
            damped = [[ata[a][b] + (lam * max(ata[a][a], 1e-12)
                                     if a == b else 0.0)
                       for b in range(n)] for a in range(n)]
            try:
                delta = _solve_linear(damped, atb)
            except ValueError:
                lam *= 10
                continue
            trial = [params[i] + delta[i] for i in range(n)]
            trial_res = residuals(trial)
            trial_cost = cost(trial_res)
            if trial_cost < cur:
                if cur - trial_cost < 1e-12 * max(1.0, cur):
                    params, res, cur = trial, trial_res, trial_cost
                    improved = True
                    lam = max(lam / 3, 1e-12)
                    break
                params, res, cur = trial, trial_res, trial_cost
                lam = max(lam / 3, 1e-12)
                improved = True
                break
            lam *= 10
            if lam > 1e12:
                break
        if not improved:
            break
    r = _rodrigues(tuple(params[:3]))
    k = intrinsics
    if refine_focal:
        k = Intrinsics(math.exp(params[6]), math.exp(params[7]), k.cx, k.cy,
                       k.width, k.height, k.k1, k.k2, k.p1, k.p2)
    pos = _scale(_mat_vec(_transpose(r), tuple(params[3:6])), -1.0)
    errors = reprojection_errors(points3d, points2d, CameraPose(pos, r, k),
                                 _no_dist(k))
    finite = [e for e in errors if math.isfinite(e)]
    rmse = math.sqrt(sum(e * e for e in finite) / len(finite)) if finite \
        else math.inf
    return CameraPose(pos, r, k), k, rmse, run


def fit_plane(points3d):
    """Least-squares plane: (centroid, unit normal, rms distance)."""
    pts = [_vec(p, 3, "point3d") for p in points3d]
    if len(pts) < 3:
        raise ValueError("fit_plane needs >= 3 points")
    cen = tuple(sum(p[i] for p in pts) / len(pts) for i in range(3))
    cov = [[sum((p[i] - cen[i]) * (p[j] - cen[j]) for p in pts)
            for j in range(3)] for i in range(3)]
    vals, vecs = _jacobi_eigen(cov)
    normal = _unit(vecs[min(range(3), key=lambda i: vals[i])])
    if normal[2] < 0:
        normal = _scale(normal, -1.0)
    rms = math.sqrt(sum(_dot(_sub(p, cen), normal) ** 2 for p in pts)
                    / len(pts))
    return cen, normal, rms


def _is_planar(points3d):
    if len(points3d) < 4:
        return False
    cen, normal, rms = fit_plane(points3d)
    extent = max(_norm(_sub(p, cen)) for p in points3d)
    return extent > _EPS and rms < 1e-6 * extent + 1e-9


def solve_planar_camera(points_plane, points2d, intrinsics,
                        plane_origin=(0.0, 0.0, 0.0),
                        plane_u=(1.0, 0.0, 0.0), plane_v=(0.0, 1.0, 0.0),
                        refine=True):
    """Solve from >=4 points on a known plane (floor/wall markers).

    points_plane are (u, v) metres in the plane; the plane sits at
    plane_origin with axes plane_u/plane_v in world (Z-up)."""
    pp = [_vec(p, 2, "point_plane") for p in points_plane]
    p2 = undistort_points(points2d, intrinsics)
    if len(pp) != len(p2) or len(pp) < 4:
        raise ValueError("solve_planar_camera needs >= 4 matched points")
    origin = _vec(plane_origin, 3, "plane_origin")
    au = _unit(_vec(plane_u, 3, "plane_u"), "plane_u")
    av_raw = _vec(plane_v, 3, "plane_v")
    av = _unit(_sub(av_raw, _scale(au, _dot(av_raw, au))), "plane_v")
    normal = _cross(au, av)
    # homography DLT (normalized)
    src, t_src, _ = _normalizer(pp, 2)
    dst, _, t_dst_inv = _normalizer(p2, 2)
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
    h = _smallest_eigenvector(rows, 9)
    h_mat = _mat_mul_rect(_mat_mul_rect(t_dst_inv,
                                        [list(h[0:3]), list(h[3:6]),
                                         list(h[6:9])]), t_src)
    m = _mat_mul(_inv3(intrinsics.matrix),
                 tuple(tuple(row) for row in h_mat))
    scale = (_norm((m[0][0], m[1][0], m[2][0])) +
             _norm((m[0][1], m[1][1], m[2][1]))) / 2
    if scale < _EPS:
        raise ValueError("degenerate planar solve")
    best = None
    for sign in (1.0, -1.0):
        r1 = _scale((m[0][0], m[1][0], m[2][0]), sign / scale)
        r2 = _scale((m[0][1], m[1][1], m[2][1]), sign / scale)
        r3 = _cross(r1, r2)
        r_plane = _orthogonalize(_transpose((r1, r2, r3)))
        t_plane = _scale((m[0][2], m[1][2], m[2][2]), sign / scale)
        # to world: R = R_plane @ A^T, t = t_plane - R @ origin
        a_mat = _transpose((au, av, normal))       # columns au, av, normal
        r = _mat_mul(r_plane, _transpose(a_mat))
        t = _sub(t_plane, _mat_vec(r, origin))
        world = [_add(origin, _add(_scale(au, u), _scale(av, v)))
                 for u, v in pp]
        front = sum(1 for pt in world
                    if _add(_mat_vec(r, pt), t)[2] > 0)
        if best is None or front > best[0]:
            best = (front, r, t, world)
    _, r, t, world = best
    pos = _scale(_mat_vec(_transpose(r), t), -1.0)
    pose, k, iters = CameraPose(pos, r, intrinsics), intrinsics, 0
    if refine:
        pose, k, _, iters = _lm_refine(world, p2, pose, k)
    errors = reprojection_errors(world, p2, pose, _no_dist(k))
    return CameraSolve(pose, k, _rmse(errors), max(errors), errors,
                       list(range(len(pp))), "planar-homography+lm", iters)


def _rmse(errors):
    finite = [e for e in errors if math.isfinite(e)]
    return math.sqrt(sum(e * e for e in finite) / len(finite)) \
        if finite else math.inf


def _solve_once(points3d, points2d, intrinsics, refine_focal, refine=True):
    if intrinsics is not None and _is_planar(points3d):
        cen, normal, _ = fit_plane(points3d)
        helper = (0.0, 0.0, 1.0) if abs(normal[2]) < 0.9 else (1.0, 0.0, 0.0)
        au = _unit(_cross(helper, normal))
        av = _cross(normal, au)
        plane_pts = [(_dot(_sub(p, cen), au), _dot(_sub(p, cen), av))
                     for p in points3d]
        return solve_planar_camera(plane_pts, points2d, intrinsics,
                                   cen, au, av, refine=refine)
    p = _dlt_projection(points3d, points2d)
    pose, k = _pose_from_projection(p, points3d, intrinsics)
    iters = 0
    if refine:
        pose, k, _, iters = _lm_refine(points3d, points2d, pose, k,
                                       refine_focal=refine_focal)
    errors = reprojection_errors(points3d, points2d, pose, _no_dist(k))
    method = "dlt+lm" + ("+focal" if refine_focal else "") \
        + ("" if intrinsics else " (K estimated)")
    return CameraSolve(pose, k, _rmse(errors), max(errors), errors,
                       list(range(len(points3d))), method, iters)


def solve_camera(points3d, points2d, intrinsics=None, *, ransac=False,
                 ransac_threshold_px=3.0, ransac_iterations=300, seed=1,
                 refine_focal=False):
    """Solve camera pose (and intrinsics, if not given) from correspondences.

    Needs >=6 points (>=4 if coplanar and intrinsics given).  With
    ``ransac=True`` gross marker outliers are rejected and reported via
    ``result.inliers``; the final fit uses inliers only."""
    p3 = [_vec(p, 3, "point3d") for p in points3d]
    if len(p3) != len(points2d):
        raise ValueError("points3d/points2d length mismatch")
    p2 = undistort_points(points2d, intrinsics) if intrinsics else \
        [_vec(p, 2, "point2d") for p in points2d]
    planar_ok = intrinsics is not None and _is_planar(p3)
    if len(p3) < (4 if planar_ok else 6):
        raise ValueError(f"solve_camera needs >= {4 if planar_ok else 6} "
                         f"points, got {len(p3)}")
    if not ransac or len(p3) < 8:
        return _solve_once(p3, p2, intrinsics, refine_focal)
    rng = random.Random(seed)
    sample_n = 4 if planar_ok else 6
    best_inliers = []
    for _ in range(ransac_iterations):
        idx = rng.sample(range(len(p3)), sample_n)
        try:
            cand = _solve_once([p3[i] for i in idx], [p2[i] for i in idx],
                               intrinsics, False, refine=False)
        except ValueError:
            continue
        errors = reprojection_errors(p3, p2, cand.pose,
                                     _no_dist(cand.intrinsics))
        inliers = [i for i, e in enumerate(errors)
                   if e <= ransac_threshold_px]
        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            if len(inliers) == len(p3):
                break
    if len(best_inliers) < sample_n:
        raise ValueError("RANSAC found no consistent camera "
                         f"(best {len(best_inliers)} inliers)")
    result = None
    for _ in range(3):       # refit, then recount inliers (LO-RANSAC)
        result = _solve_once([p3[i] for i in best_inliers],
                             [p2[i] for i in best_inliers], intrinsics,
                             refine_focal)
        errors = reprojection_errors(p3, p2, result.pose,
                                     _no_dist(result.intrinsics))
        recount = [i for i, e in enumerate(errors)
                   if e <= ransac_threshold_px]
        if len(recount) <= len(best_inliers):
            break
        best_inliers = recount
    result.errors_px = reprojection_errors(p3, p2, result.pose,
                                           _no_dist(result.intrinsics))
    result.inliers = best_inliers
    result.rmse_px = _rmse([result.errors_px[i] for i in best_inliers])
    result.max_error_px = max(result.errors_px[i] for i in best_inliers)
    result.method += "+ransac"
    return result


def solve_camera_sequence(points3d, tracks2d, intrinsics=None, **kwargs):
    """Solve one camera per frame.  tracks2d[frame] = [(x, y)|None, ...]
    aligned with points3d; frames with too few markers -> None."""
    out = []
    for frame in tracks2d:
        idx = [i for i, uv in enumerate(frame) if uv is not None]
        if len(idx) < 4:
            out.append(None)
            continue
        try:
            out.append(solve_camera([points3d[i] for i in idx],
                                    [frame[i] for i in idx],
                                    intrinsics, **kwargs))
        except ValueError:
            out.append(None)
    return out


def triangulate(views, refine=True):
    """Triangulate one 3D point.  views = [(pose, intrinsics, (x, y)), ...]
    (pose may be a CameraSolve).  Returns (point, rmse_px)."""
    if len(views) < 2:
        raise ValueError("triangulate needs >= 2 views")
    rows, norm_views = [], []
    for pose, k, uv in views:
        if isinstance(pose, CameraSolve):
            k = k or pose.intrinsics
            pose = pose.pose
        uv = undistort_points([uv], k)[0]
        norm_views.append((pose, k, uv))
        p = [[k.fx * pose.rotation[0][j] + k.cx * pose.rotation[2][j]
              for j in range(3)] + [k.fx * pose.t[0] + k.cx * pose.t[2]],
             [k.fy * pose.rotation[1][j] + k.cy * pose.rotation[2][j]
              for j in range(3)] + [k.fy * pose.t[1] + k.cy * pose.t[2]],
             list(pose.rotation[2]) + [pose.t[2]]]
        rows.append([uv[1] * p[2][j] - p[1][j] for j in range(4)])
        rows.append([p[0][j] - uv[0] * p[2][j] for j in range(4)])
    h = _smallest_eigenvector(rows, 4)
    if abs(h[3]) < _EPS:
        raise ValueError("triangulation degenerate (parallel rays?)")
    point = tuple(h[i] / h[3] for i in range(3))
    if refine:  # Gauss-Newton on reprojection error, numeric Jacobian
        for _ in range(30):
            def res(pt):
                out = []
                for pose, k, uv in norm_views:
                    proj = project_points([pt], pose, _no_dist(k))[0]
                    out += [1e4, 1e4] if proj is None else \
                        [proj[0] - uv[0], proj[1] - uv[1]]
                return out
            cur = res(point)
            jac = []
            for j in range(3):
                trial = list(point)
                trial[j] += 1e-6
                r2 = res(tuple(trial))
                jac.append([(r2[i] - cur[i]) / 1e-6
                            for i in range(len(cur))])
            ata = [[sum(jac[a][i] * jac[b][i] for i in range(len(cur)))
                    for b in range(3)] for a in range(3)]
            atb = [-sum(jac[a][i] * cur[i] for i in range(len(cur)))
                   for a in range(3)]
            for a in range(3):
                ata[a][a] += 1e-9
            try:
                delta = _solve_linear(ata, atb)
            except ValueError:
                break
            point = tuple(point[i] + delta[i] for i in range(3))
            if _norm(delta) < 1e-10:
                break
    errors = []
    for pose, k, uv in norm_views:
        proj = project_points([point], pose, _no_dist(k))[0]
        errors.append(math.inf if proj is None else math.dist(proj, uv))
    return point, _rmse(errors)


def bundle_adjust(cameras, points3d, observations, iterations=8):
    """Block-coordinate bundle adjustment.

    cameras: [CameraSolve|CameraPose] with intrinsics; observations:
    observations[cam][point] = (x, y) or None.  Camera 0 is held fixed and
    the cam0-cam1 distance is preserved (gauge).  Returns
    (cameras, points, rmse_before, rmse_after) as CameraSolve list."""
    poses, ks = [], []
    for cam in cameras:
        if isinstance(cam, CameraSolve):
            poses.append(cam.pose)
            ks.append(cam.intrinsics)
        else:
            if cam.intrinsics is None:
                raise ValueError("bundle_adjust cameras need intrinsics")
            poses.append(cam)
            ks.append(cam.intrinsics)
    points = [_vec(p, 3, "point3d") for p in points3d]
    observations = [[undistort_points([uv], ks[ci])[0] if uv is not None
                     else None for uv in row]
                    for ci, row in enumerate(observations)]
    ks = [_no_dist(k) for k in ks]
    if len(observations) != len(poses) or \
            any(len(o) != len(points) for o in observations):
        raise ValueError("observations must be [camera][point]")

    def total_rmse(poses_, points_):
        errs = []
        for ci, pose in enumerate(poses_):
            for pi, uv in enumerate(observations[ci]):
                if uv is not None:
                    errs += reprojection_errors([points_[pi]], [uv], pose,
                                                ks[ci])
        return _rmse(errs)

    before = total_rmse(poses, points)
    best_rmse, best = before, (list(poses), list(points))
    gauge = _norm(_sub(poses[1].position, poses[0].position)) \
        if len(poses) > 1 else 0.0
    for _ in range(iterations):
        # points step
        new_points = []
        for pi, pt in enumerate(points):
            views = [(poses[ci], ks[ci], observations[ci][pi])
                     for ci in range(len(poses))
                     if observations[ci][pi] is not None]
            if len(views) >= 2:
                try:
                    new_points.append(triangulate(views)[0])
                    continue
                except ValueError:
                    pass
            new_points.append(pt)
        points = new_points
        # cameras step (camera 0 fixed)
        new_poses = [poses[0]]
        for ci in range(1, len(poses)):
            idx = [pi for pi in range(len(points))
                   if observations[ci][pi] is not None]
            if len(idx) >= 4:
                pose, _, _, _ = _lm_refine(
                    [points[pi] for pi in idx],
                    [observations[ci][pi] for pi in idx], poses[ci], ks[ci])
                new_poses.append(pose)
            else:
                new_poses.append(poses[ci])
        poses = new_poses
        if gauge > _EPS:  # restore scale gauge around camera 0
            cur = _norm(_sub(poses[1].position, poses[0].position))
            if cur > _EPS and abs(cur - gauge) > 1e-12:
                s = gauge / cur
                origin = poses[0].position
                points = [_add(origin, _scale(_sub(p, origin), s))
                          for p in points]
                poses = [poses[0]] + [
                    CameraPose(_add(origin, _scale(_sub(p.position, origin),
                                                   s)), p.rotation,
                               p.intrinsics) for p in poses[1:]]
        rmse = total_rmse(poses, points)
        if rmse < best_rmse - 1e-12:
            best_rmse, best = rmse, (list(poses), list(points))
        else:
            break
    poses, points = best
    out = []
    for ci, pose in enumerate(poses):
        errs = [reprojection_errors([points[pi]], [observations[ci][pi]],
                                    pose, ks[ci])[0]
                if observations[ci][pi] is not None else math.inf
                for pi in range(len(points))]
        seen = [e for e in errs if math.isfinite(e)]
        out.append(CameraSolve(pose, ks[ci], _rmse(seen),
                               max(seen) if seen else math.inf, errs,
                               [pi for pi in range(len(points))
                                if observations[ci][pi] is not None],
                               "bundle-adjust"))
    return out, points, before, best_rmse


def ground_align(points3d, floor_indices=None):
    """Similarity that puts a fitted floor plane on z=0 (Blender 'floor').

    Returns (transform_fn, info): transform_fn maps world points into the
    aligned frame; info has plane normal/rms before alignment."""
    pts = [_vec(p, 3, "point3d") for p in points3d]
    floor = [pts[i] for i in floor_indices] if floor_indices else pts
    cen, normal, rms = fit_plane(floor)
    # rotation taking normal -> +Z (Rodrigues on cross axis)
    axis = _cross(normal, (0.0, 0.0, 1.0))
    if _norm(axis) < 1e-9:
        rot = ((1, 0, 0), (0, 1, 0), (0, 0, 1)) if normal[2] > 0 else \
            ((1, 0, 0), (0, -1, 0), (0, 0, -1))
    else:
        angle = math.acos(max(-1.0, min(1.0, normal[2])))
        rot = _rodrigues(_scale(_unit(axis), angle))

    def transform(point):
        return _mat_vec(rot, _sub(_vec(point, 3, "point3d"), cen))

    return transform, {"plane_centroid": cen, "plane_normal": normal,
                       "plane_rms_m": rms}


# ------------------------------------------------------------ marker tracks
@dataclass
class TrackPoint:
    frame: int
    position: tuple = None        # (x, y) px, None when lost
    score: float = 0.0            # NCC -1..1 at the match
    status: str = "lost"          # "seed" | "tracked" | "lost" | "filled"


@dataclass
class MarkerTrack:
    name: str
    points: list = field(default_factory=list)   # [TrackPoint] per frame

    @property
    def positions(self):
        return [p.position for p in self.points]

    @property
    def tracked_count(self):
        return sum(1 for p in self.points if p.position is not None)

    @property
    def mean_score(self):
        got = [p.score for p in self.points if p.position is not None]
        return sum(got) / len(got) if got else 0.0

    def summary(self):
        return {"name": self.name, "frames": len(self.points),
                "tracked": self.tracked_count,
                "mean_score": round(self.mean_score, 4)}


def _frame_accessor(frame, frame_size):
    """Return (width, height, get(x, y)) for rows-of-numbers or flat bytes."""
    if isinstance(frame, (bytes, bytearray)):
        if not frame_size:
            raise ValueError("flat bytes frames need frame_size=(w, h)")
        w, h = frame_size
        if len(frame) < w * h:
            raise ValueError("frame bytes shorter than frame_size")
        return w, h, lambda x, y: frame[y * w + x]
    rows = list(frame)
    if not rows:
        raise ValueError("empty frame")
    h, w = len(rows), len(rows[0])
    return w, h, lambda x, y: rows[y][x]


def _patch(get, w, h, cx, cy, radius):
    """Template patch values + offset list, clipped to the frame."""
    vals, offs = [], []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            x, y = cx + dx, cy + dy
            if 0 <= x < w and 0 <= y < h:
                vals.append(float(get(x, y)))
                offs.append((dx, dy))
    return vals, offs


def _ncc(template, candidate):
    n = len(template)
    mt = sum(template) / n
    mc = sum(candidate) / n
    num = sum((a - mt) * (b - mc) for a, b in zip(template, candidate))
    den = math.sqrt(sum((a - mt) ** 2 for a in template) *
                    sum((b - mc) ** 2 for b in candidate))
    return num / den if den > _EPS else -1.0


def _subpixel(scores, cx, cy):
    """Parabolic peak refinement on a {(x, y): score} grid."""
    def offset(neg, mid, pos):
        den = neg - 2 * mid + pos
        if abs(den) < _EPS:
            return 0.0
        return max(-0.5, min(0.5, 0.5 * (neg - pos) / den))
    mid = scores[(cx, cy)]
    dx = offset(scores.get((cx - 1, cy), mid), mid,
                scores.get((cx + 1, cy), mid))
    dy = offset(scores.get((cx, cy - 1), mid), mid,
                scores.get((cx, cy + 1), mid))
    return cx + dx, cy + dy


def track_template(frames, seed, *, template_radius=5, search_radius=12,
                   min_score=0.6, frame_size=None, update_template=0.0,
                   centroid_refine=False,
                   name="marker"):
    """Track one marker from a seed (x, y) in frame 0 by template NCC.

    Velocity prediction centres each search; a frame whose best NCC is
    below ``min_score`` is reported lost (position None) and the search
    continues around the prediction, so brief occlusions can reacquire.
    ``update_template`` in 0..1 blends the template toward each match
    (helps slow appearance change, risks drift -- default off).
    ``centroid_refine=True`` refines bright-dot markers by intensity
    centroid (subpixel; wrong for textured patches, hence opt-in)."""
    frames = list(frames)
    if not frames:
        raise ValueError("track_template needs >= 1 frame")
    if template_radius < 1 or search_radius < 1:
        raise ValueError("radii must be >= 1")
    if not 0.0 <= update_template <= 1.0:
        raise ValueError("update_template must be 0..1")
    sx, sy = _vec(seed, 2, "seed")
    w, h, get = _frame_accessor(frames[0], frame_size)
    template, offs = _patch(get, w, h, round(sx), round(sy), template_radius)
    if len(template) < 9:
        raise ValueError("seed too close to frame edge for template")
    if max(template) - min(template) < 1e-6:
        raise ValueError("template patch is flat -- pick a textured marker")
    track = MarkerTrack(name, [TrackPoint(0, (sx, sy), 1.0, "seed")])
    pos, vel = (sx, sy), (0.0, 0.0)
    for fi in range(1, len(frames)):
        w, h, get = _frame_accessor(frames[fi], frame_size)
        pred = (pos[0] + vel[0], pos[1] + vel[1])
        cx, cy = round(pred[0]), round(pred[1])
        scores = {}
        best, best_xy = -2.0, None
        for y in range(max(0, cy - search_radius),
                       min(h, cy + search_radius + 1)):
            for x in range(max(0, cx - search_radius),
                           min(w, cx + search_radius + 1)):
                cand = []
                ok = True
                for dx, dy in offs:
                    px, py = x + dx, y + dy
                    if not (0 <= px < w and 0 <= py < h):
                        ok = False
                        break
                    cand.append(float(get(px, py)))
                if not ok:
                    continue
                s = _ncc(template, cand)
                scores[(x, y)] = s
                if s > best:
                    best, best_xy = s, (x, y)
        if best_xy is None or best < min_score:
            track.points.append(TrackPoint(fi, None, max(best, -1.0), "lost"))
            pos = pred                     # keep predicting through the gap
            continue
        new_pos = _subpixel(scores, *best_xy)
        if centroid_refine:
            bx, by = best_xy
            vals = [(x, y, float(get(x, y)))
                    for y in range(max(0, by - template_radius),
                                   min(h, by + template_radius + 1))
                    for x in range(max(0, bx - template_radius),
                                   min(w, bx + template_radius + 1))]
            lo = min(v for _, _, v in vals)
            hi = max(v for _, _, v in vals)
            thresh = lo + 0.5 * (hi - lo)
            weights = [(x, y, v - thresh) for x, y, v in vals if v > thresh]
            total = sum(wt for _, _, wt in weights)
            if total > _EPS:
                new_pos = (sum(x * wt for x, _, wt in weights) / total,
                           sum(y * wt for _, y, wt in weights) / total)
        vel = (new_pos[0] - pos[0], new_pos[1] - pos[1])
        pos = new_pos
        track.points.append(TrackPoint(fi, pos, best, "tracked"))
        if update_template:
            cand, _ = _patch(get, w, h, best_xy[0], best_xy[1],
                             template_radius)
            if len(cand) == len(template):
                a = update_template
                template = [(1 - a) * t + a * c
                            for t, c in zip(template, cand)]
    return track


def track_markers(frames, seeds, **kwargs):
    """Track many markers: seeds {name: (x, y)} -> {name: MarkerTrack}."""
    frames = list(frames)
    return {name: track_template(frames, seed, name=name, **kwargs)
            for name, seed in seeds.items()}


def interpolate_gaps(positions, max_gap=None):
    """Linear-fill None gaps (interior only; ends stay None)."""
    out = list(positions)
    n, i = len(out), 0
    while i < n:
        if out[i] is not None:
            i += 1
            continue
        j = i
        while j < n and out[j] is None:
            j += 1
        if i > 0 and j < n and (max_gap is None or j - i <= max_gap):
            a, b = out[i - 1], out[j]
            for k in range(i, j):
                t = (k - i + 1) / (j - i + 1)
                out[k] = tuple(a[d] + (b[d] - a[d]) * t
                               for d in range(len(a)))
        i = j
    return out


def smooth_track(positions, window=5):
    """Centred moving average over present points (None stays None)."""
    if window < 1 or window % 2 == 0:
        raise ValueError("window must be a positive odd number")
    half, out = window // 2, []
    for i, p in enumerate(positions):
        if p is None:
            out.append(None)
            continue
        near = [positions[j] for j in range(max(0, i - half),
                                            min(len(positions), i + half + 1))
                if positions[j] is not None]
        out.append(tuple(sum(q[d] for q in near) / len(near)
                         for d in range(len(p))))
    return out


def clean_track(track, *, max_gap=5, median_window=5, smooth_window=0):
    """Median-despike + gap-fill (+ optional smooth) a MarkerTrack.

    Returns a new MarkerTrack; filled points get status "filled" and
    score 0 so solved-from-cleaned data stays distinguishable."""
    positions = track.positions
    if median_window and median_window > 1:
        if median_window % 2 == 0:
            raise ValueError("median_window must be odd")
        half, despiked = median_window // 2, []
        for i, p in enumerate(positions):
            if p is None:
                despiked.append(None)
                continue
            near = [positions[j] for j in
                    range(max(0, i - half),
                          min(len(positions), i + half + 1))
                    if positions[j] is not None]
            med = tuple(sorted(q[d] for q in near)[len(near) // 2]
                        for d in range(len(p)))
            despiked.append(med if math.dist(p, med) > 3.0 else p)
        positions = despiked
    positions = interpolate_gaps(positions, max_gap=max_gap)
    if smooth_window:
        positions = smooth_track(positions, smooth_window)
    points = []
    for old, pos in zip(track.points, positions):
        if pos is None:
            points.append(TrackPoint(old.frame, None, old.score, "lost"))
        elif old.position is None:
            points.append(TrackPoint(old.frame, pos, 0.0, "filled"))
        else:
            points.append(TrackPoint(old.frame, pos, old.score, old.status))
    return MarkerTrack(track.name, points)


# -------------------------------------------------------------------- mocap
@dataclass
class MocapJoint:
    name: str
    parent: str = None
    offset: tuple = (0.0, 0.0, 0.0)    # metres, parent space, Z-up
    channels: list = field(default_factory=list)
    end_site: bool = False


@dataclass
class MocapClip:
    """BVH mocap: hierarchy + per-frame channel values (degrees/metres)."""
    joints: list = field(default_factory=list)     # [MocapJoint], FK order
    frames: list = field(default_factory=list)     # [[channel values]]
    frame_time: float = 1.0 / 30.0
    name: str = "mocap"
    source_units: str = "m"

    @property
    def fps(self):
        return 1.0 / self.frame_time if self.frame_time else 0.0

    @property
    def duration(self):
        return len(self.frames) * self.frame_time

    @property
    def joint_names(self):
        return [j.name for j in self.joints]

    @property
    def channel_count(self):
        return sum(len(j.channels) for j in self.joints)

    def _channel_values(self, frame):
        """Channel row at fractional frame (linear interpolation)."""
        if not self.frames:
            raise ValueError("mocap clip has no frames")
        f = max(0.0, min(float(frame), len(self.frames) - 1.0))
        lo, hi = int(math.floor(f)), int(math.ceil(f))
        if lo == hi:
            return list(self.frames[lo])
        t = f - lo
        return [a + (b - a) * t
                for a, b in zip(self.frames[lo], self.frames[hi])]

    def joint_transforms(self, frame=0):
        """{joint: (world_position, world_rotation 3x3)} by FK at a frame.

        Rotations compose in listed channel order (R = R1 @ R2 @ ...),
        the common BVH interpretation; positions are Z-up metres."""
        values = self._channel_values(frame)
        world, cursor = {}, 0
        for joint in self.joints:
            local_pos = list(joint.offset)
            local_rot = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
            for channel in joint.channels:
                value = values[cursor]
                cursor += 1
                axis = channel[0].upper()
                if channel.endswith("position"):
                    local_pos["XYZ".index(axis)] = value
                elif channel.endswith("rotation"):
                    ang = math.radians(value)
                    axis_vec = {"X": (1, 0, 0), "Y": (0, 1, 0),
                                "Z": (0, 0, 1)}[axis]
                    local_rot = _mat_mul(
                        local_rot, _rodrigues(_scale(axis_vec, ang)))
                else:
                    raise ValueError(f"unknown BVH channel {channel!r}")
            if joint.parent is None:
                world[joint.name] = (tuple(local_pos), local_rot)
            else:
                p_pos, p_rot = world[joint.parent]
                world[joint.name] = (
                    _add(p_pos, _mat_vec(p_rot, tuple(local_pos))),
                    _mat_mul(p_rot, local_rot))
        return world

    def joint_positions(self, frame=0):
        return {name: pos for name, (pos, _)
                in self.joint_transforms(frame).items()}

    def sample_positions(self, time_seconds):
        """Joint positions at a time (interpolated between frames)."""
        return self.joint_positions(time_seconds / self.frame_time
                                    if self.frame_time else 0)

    def root_trajectory(self):
        roots = [j.name for j in self.joints if j.parent is None]
        if not roots:
            return []
        return [self.joint_positions(f)[roots[0]]
                for f in range(len(self.frames))]

    def to_marker_tracks(self):
        """{joint: [(x, y, z) per frame]} -- feeds triangulation/retarget."""
        tracks = {j.name: [] for j in self.joints}
        for f in range(len(self.frames)):
            for name, pos in self.joint_positions(f).items():
                tracks[name].append(pos)
        return tracks

    def summary(self):
        return {"name": self.name, "joints": len(self.joints),
                "channels": self.channel_count, "frames": len(self.frames),
                "fps": round(self.fps, 3), "duration_s": round(self.duration, 3)}


def _read_source(source, suffix):
    """Path or raw text -> text."""
    if isinstance(source, (str, Path)) and "\n" not in str(source) \
            and Path(source).exists():
        return Path(source).read_text(encoding="utf-8", errors="replace"), \
            Path(source).stem
    if isinstance(source, (bytes, bytearray)):
        return bytes(source).decode("utf-8", "replace"), "mocap"
    return str(source), "mocap"


def _yup_to_zup(vec):
    """BVH Y-up (x right, y up, z toward viewer) -> Ashen Z-up."""
    x, y, z = vec
    return (x, -z, y)


def load_bvh(source, *, scale=None, convert_up=True):
    """Load BVH mocap (path or text) into a MocapClip, Z-up metres.

    BVH files are conventionally centimetres/Y-up: when ``scale`` is not
    given, offsets whose magnitude looks like centimetres (root offset or
    any bone > 3 units) are scaled 0.01 and reported in
    ``clip.source_units``.  Pass scale=1.0 / 0.01 to force.  Rotation
    channels are remapped with the up-axis conversion so FK positions
    come out Z-up directly."""
    text, name = _read_source(source, ".bvh")
    hier, sep, motion = text.partition("MOTION")
    if not sep:
        raise ValueError("BVH has no MOTION section")
    tokens = re.findall(r"[{}]|[^\s{}]+", hier)
    joints, stack, i = [], [], 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("ROOT", "JOINT"):
            if i + 1 >= len(tokens):
                raise ValueError("truncated BVH hierarchy")
            joint = MocapJoint(tokens[i + 1],
                               stack[-1].name if stack else None)
            joints.append(joint)
            stack.append(joint)
            i += 2
        elif tok == "End":
            joint = MocapJoint(
                (stack[-1].name + "_end") if stack else "end",
                stack[-1].name if stack else None, end_site=True)
            joints.append(joint)
            stack.append(joint)
            i += 2
        elif tok == "OFFSET":
            stack[-1].offset = tuple(float(tokens[i + k]) for k in (1, 2, 3))
            i += 4
        elif tok == "CHANNELS":
            n = int(tokens[i + 1])
            stack[-1].channels = tokens[i + 2:i + 2 + n]
            i += 2 + n
        elif tok == "}":
            if stack:
                stack.pop()
            i += 1
        else:
            i += 1
    if not joints:
        raise ValueError("no joints in BVH")
    frames, frame_time, rows = 0, 1.0 / 30.0, []
    for line in motion.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "Frames:":
            frames = int(parts[1])
        elif parts[0] == "Frame" and len(parts) > 2:
            frame_time = float(parts[2])
        else:
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    channel_count = sum(len(j.channels) for j in joints)
    for row in rows:
        if len(row) != channel_count:
            raise ValueError(f"BVH motion row has {len(row)} values, "
                             f"hierarchy declares {channel_count} channels")
    if frames and len(rows) != frames:
        rows = rows[:frames] if len(rows) > frames else rows
    if scale is None:
        biggest = max(_norm(j.offset) for j in joints)
        scale = 0.01 if biggest > 3.0 else 1.0
    units = "cm" if scale == 0.01 else "m"
    # remap offsets / position channels / rotation axes into Z-up:
    # (x, y, z)_bvh -> (x, -z, y); rotation about X stays X, about Y
    # becomes about Z, about Z becomes about -Y (sign flip on the angle,
    # applied to the channel values below).
    axis_map = {"X": ("X", 1.0), "Y": ("Z", 1.0), "Z": ("Y", -1.0)}
    signs = []
    for joint in joints:
        joint.offset = _scale(_yup_to_zup(joint.offset), scale) \
            if convert_up else _scale(joint.offset, scale)
        new_channels = []
        for channel in joint.channels:
            axis, kind = channel[0].upper(), channel[1:]
            if convert_up:
                new_axis, sign = axis_map[axis]
                # position channels: Y<->Z swap with sign on new Y
                if kind == "position":
                    sign = -1.0 if axis == "Z" else 1.0
                signs.append((sign, kind))
                new_channels.append(new_axis + kind)
            else:
                signs.append((1.0, kind))
                new_channels.append(channel)
        joint.channels = new_channels
    scaled_rows = []
    for row in rows:
        scaled_rows.append([
            value * sign * (scale if kind == "position" else 1.0)
            for value, (sign, kind) in zip(row, signs)])
    return MocapClip(joints, scaled_rows, frame_time, name, units)


def write_bvh(clip, path=None):
    """Serialize a MocapClip back to BVH text (Z-up metres, as stored).

    Note: this writes the clip's current (converted) axes/units, so a
    load->write->load round-trip needs convert_up=False, scale=1.0."""
    children, roots = {}, []
    for joint in clip.joints:
        if joint.parent is None:
            roots.append(joint)
        else:
            children.setdefault(joint.parent, []).append(joint)
    lines = ["HIERARCHY"]

    def emit(joint, depth, is_root):
        pad = "  " * depth
        if joint.end_site:
            lines.append(f"{pad}End Site")
        else:
            lines.append(f"{pad}{'ROOT' if is_root else 'JOINT'} {joint.name}")
        lines.append(f"{pad}{{")
        o = joint.offset
        lines.append(f"{pad}  OFFSET {o[0]:.9g} {o[1]:.9g} {o[2]:.9g}")
        if joint.channels:
            lines.append(f"{pad}  CHANNELS {len(joint.channels)} "
                         + " ".join(joint.channels))
        for child in children.get(joint.name, []):
            emit(child, depth + 1, False)
        lines.append(f"{pad}}}")

    for root in roots:
        emit(root, 0, True)
    lines += ["MOTION", f"Frames: {len(clip.frames)}",
              f"Frame Time: {clip.frame_time:.9g}"]
    lines += [" ".join(f"{v:.9g}" for v in row) for row in clip.frames]
    text = "\n".join(lines) + "\n"
    if path:
        Path(path).write_text(text, encoding="utf-8")
    return text


@dataclass
class MarkerSet:
    """Named 3D markers over time (TRC / CSV mocap), Z-up metres."""
    names: list = field(default_factory=list)
    frames: list = field(default_factory=list)   # [{name: (x,y,z)|None}]
    fps: float = 30.0
    name: str = "markers"

    def positions(self, frame):
        return self.frames[frame]

    def track(self, marker):
        return [f.get(marker) for f in self.frames]

    def summary(self):
        return {"name": self.name, "markers": len(self.names),
                "frames": len(self.frames), "fps": self.fps}


def load_trc(source, *, scale=None):
    """Load a TRC marker file (path or text).  Units from the header
    (mm/cm/m); Y-up data is converted to Z-up."""
    text, name = _read_source(source, ".trc")
    lines = [ln.rstrip("\n") for ln in text.splitlines() if ln.strip()]
    if len(lines) < 4 or "PathFileType" not in lines[0]:
        raise ValueError("not a TRC file (missing PathFileType header)")
    header = lines[1].split()
    values = lines[2].split()
    meta = dict(zip(header, values))
    fps = float(meta.get("DataRate", 30))
    units = meta.get("Units", "mm").lower()
    if scale is None:
        scale = {"mm": 0.001, "cm": 0.01, "m": 1.0}.get(units, 0.001)
    marker_line = next((ln for ln in lines if ln.startswith("Frame#")), None)
    if marker_line is None:
        raise ValueError("TRC has no Frame# marker header")
    names = marker_line.split()[2:]
    data_start = lines.index(marker_line) + 2   # skip X1 Y1 Z1 sub-header
    frames = []
    for line in lines[data_start:]:
        parts = line.split()
        if len(parts) < 2:
            continue
        nums = parts[2:]
        frame = {}
        for mi, marker in enumerate(names):
            chunk = nums[mi * 3:mi * 3 + 3]
            if len(chunk) < 3:
                frame[marker] = None
                continue
            try:
                xyz = tuple(float(v) * scale for v in chunk)
            except ValueError:
                frame[marker] = None
                continue
            frame[marker] = _yup_to_zup(xyz)
        frames.append(frame)
    return MarkerSet(names, frames, fps, name)


def load_marker_csv(source, *, fps=30.0, scale=1.0):
    """Load long-format marker CSV: frame,marker,x,y,z (header required,
    already Z-up metres unless scale says otherwise)."""
    text, name = _read_source(source, ".csv")
    reader = csv.DictReader(io.StringIO(text))
    fields = {f.lower(): f for f in (reader.fieldnames or [])}
    for needed in ("frame", "marker", "x", "y", "z"):
        if needed not in fields:
            raise ValueError(f"marker CSV needs a {needed!r} column")
    by_frame, names = {}, []
    for row in reader:
        frame = int(float(row[fields["frame"]]))
        marker = row[fields["marker"]].strip()
        if marker not in names:
            names.append(marker)
        try:
            pos = tuple(float(row[fields[axis]]) * scale
                        for axis in ("x", "y", "z"))
        except (TypeError, ValueError):
            pos = None
        by_frame.setdefault(frame, {})[marker] = pos
    if not by_frame:
        raise ValueError("marker CSV has no rows")
    frames = [by_frame.get(f, {}) for f in range(max(by_frame) + 1)]
    return MarkerSet(names, frames, fps, name)


def mocap_to_armature(clip, frame=0):
    """Build a rigging.Armature whose bones sit at the mocap joints.

    Each non-root joint becomes a bone parent->joint; end sites become
    short terminal bones.  Returns the Armature (rest = this frame)."""
    try:
        from .rigging import Armature
    except ImportError:                      # imported as a top module
        from rigging import Armature
    positions = clip.joint_positions(frame)
    arm = Armature(clip.name)
    by_name = {j.name: j for j in clip.joints}
    for joint in clip.joints:
        if joint.parent is None:
            continue
        head, tail = positions[joint.parent], positions[joint.name]
        if math.dist(head, tail) < 1e-9:
            tail = _add(tail, (0.0, 0.0, 0.01))
        # bone named for its tail joint; parent bone ends at this
        # joint's parent (root's children start new chains)
        parent_bone = joint.parent if joint.parent in arm else None
        arm.add_bone(joint.name, head, tail, parent=parent_bone)
    return arm


def retarget_to_armature(clip, armature, mapping, frame=0):
    """Aim armature bones at mocap joints for one frame.

    mapping: {bone_name: (joint_name, child_joint_name)}.  Bones are
    processed parents-first; each is rotated (world axis) so its
    direction matches joint->child_joint, and the root bone is moved so
    its head sits on its joint.  Returns {bone: tail_error_metres} --
    nonzero when bone length != mocap segment length (no stretch)."""
    positions = clip.joint_positions(frame)
    errors = {}
    order = [n for n in armature.names if n in mapping]
    # parents first: armature.names is insertion order; sort by depth
    def depth(name):
        d, seen = 0, name
        while armature.bone(seen).parent:
            seen = armature.bone(seen).parent
            d += 1
        return d
    for bone_name in sorted(order, key=depth):
        joint, child = mapping[bone_name]
        if joint not in positions or child not in positions:
            raise ValueError(f"mapping joint {joint!r}/{child!r} not in clip")
        target_dir = _sub(positions[child], positions[joint])
        if armature.bone(bone_name).parent is None:
            offset = _sub(positions[joint], armature.head(bone_name))
            armature.move(bone_name, offset)
        head, tail = armature.head(bone_name), armature.tail(bone_name)
        cur_dir = _sub(tail, head)
        if _norm(cur_dir) < _EPS or _norm(target_dir) < _EPS:
            errors[bone_name] = math.dist(tail, positions[child])
            continue
        axis = _cross(_unit(cur_dir), _unit(target_dir))
        cosang = max(-1.0, min(1.0, _dot(_unit(cur_dir),
                                         _unit(target_dir))))
        angle = math.degrees(math.acos(cosang))
        if _norm(axis) > 1e-9 and angle > 1e-9:
            armature.rotate(bone_name, axis=_unit(axis), degrees=angle)
        elif angle > 90:      # antiparallel: flip around any perpendicular
            perp = _cross(_unit(cur_dir), (0.0, 0.0, 1.0))
            if _norm(perp) < 1e-9:
                perp = _cross(_unit(cur_dir), (1.0, 0.0, 0.0))
            armature.rotate(bone_name, axis=_unit(perp), degrees=180.0)
        errors[bone_name] = math.dist(armature.tail(bone_name),
                                      positions[child])
    return errors


# ------------------------------------------- auto features / KLT / planar
# Wave 8: automatic Shi-Tomasi corners, pyramidal Lucas-Kanade (KLT)
# optical flow, homography planar tracking and similarity-transform
# video stabilization -- the Blender Movie Clip "detect features /
# track / plane track / stabilize" workflow, stdlib only.

@dataclass(frozen=True)
class Feature:
    """One auto-detected corner (Shi-Tomasi score = min eigenvalue)."""
    x: float
    y: float
    score: float = 0.0

    @property
    def position(self):
        return (self.x, self.y)


@dataclass
class KLTResult:
    """klt_track output, aligned with the input points."""
    positions: list                 # [(x, y)] in the next frame
    status: list                    # [bool] tracked ok
    errors: list                    # forward-backward error px (or inf)
    residuals: list = field(default_factory=list)  # mean |It| grey levels

    @property
    def tracked_count(self):
        return sum(self.status)

    def summary(self):
        ok = [e for e, s in zip(self.errors, self.status) if s]
        return {"points": len(self.status), "tracked": self.tracked_count,
                "mean_fb_error_px": round(sum(ok) / len(ok), 4) if ok else None}


@dataclass
class TransformResult:
    """estimate_homography / _affine / _similarity output (3x3 matrix
    mapping source points to destination points)."""
    matrix: tuple
    inliers: list = field(default_factory=list)
    rmse_px: float = 0.0
    kind: str = "homography"

    def warp(self, points):
        return warp_points(self.matrix, points)

    def summary(self):
        return {"kind": self.kind, "inliers": len(self.inliers),
                "rmse_px": round(self.rmse_px, 4),
                "matrix": [[round(v, 6) for v in row] for row in self.matrix]}


@dataclass
class PlanarTrack:
    """track_planar output: the quad corners in every frame."""
    corners: list                   # [ [(x,y)]*4 | None ] per frame
    homographies: list = field(default_factory=list)   # frame0 -> frame
    inliers: list = field(default_factory=list)        # count per frame
    rmse_px: list = field(default_factory=list)

    @property
    def tracked_count(self):
        return sum(1 for c in self.corners if c is not None)

    def summary(self):
        ok = [r for r in self.rmse_px if r is not None]
        return {"frames": len(self.corners), "tracked": self.tracked_count,
                "mean_inliers": round(sum(self.inliers) / len(self.inliers), 1)
                if self.inliers else 0,
                "mean_rmse_px": round(sum(ok) / len(ok), 4) if ok else None}


@dataclass
class StabilizationResult:
    """stabilize output.  ``corrections[f]`` warps frame f onto the
    smoothed camera path; ``frames`` is filled only when warp=True."""
    corrections: list               # [3x3] per frame
    trajectory: list                # cumulative (x, y, angle_rad, log_scale)
    smoothed: list                  # smoothed trajectory, same shape
    jitter_before: float = 0.0      # mean |2nd difference| of (x, y), px
    jitter_after: float = 0.0
    frames: list = field(default_factory=list)
    inliers: list = field(default_factory=list)   # per frame pair

    def summary(self):
        return {"frames": len(self.corrections),
                "jitter_before_px": round(self.jitter_before, 4),
                "jitter_after_px": round(self.jitter_after, 4),
                "jitter_reduction_pct": round(
                    100 * (1 - self.jitter_after / self.jitter_before), 1)
                if self.jitter_before > _EPS else 0.0,
                "warped": len(self.frames)}


def _to_grid(frame, frame_size=None):
    w, h, get = _frame_accessor(frame, frame_size)
    return [[float(get(x, y)) for x in range(w)] for y in range(h)], w, h


def _sample(grid, w, h, x, y):
    """Bilinear sample; None outside the frame."""
    if x < 0.0 or y < 0.0 or x > w - 1 or y > h - 1:
        return None
    x0, y0 = int(x), int(y)
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    top = grid[y0][x0] * (1 - fx) + grid[y0][x1] * fx
    bot = grid[y1][x0] * (1 - fx) + grid[y1][x1] * fx
    return top * (1 - fy) + bot * fy


def _point_in_polygon(x, y, polygon):
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y) and \
                x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def detect_features(frame, *, max_features=100, quality=0.01,
                    min_distance=8.0, block_radius=2, border=None,
                    region=None, frame_size=None):
    """Auto-detect trackable corners (Shi-Tomasi, Blender "Detect
    Features").  Returns [Feature] strongest-first, at least
    ``min_distance`` px apart; ``region`` (polygon of (x, y)) restricts
    detection to inside it (planar targets).  Flat frames -> []."""
    if max_features < 1 or min_distance < 0 or block_radius < 1:
        raise ValueError("bad max_features/min_distance/block_radius")
    grid, w, h = _to_grid(frame, frame_size)
    if border is None:
        border = block_radius + 2
    # gradients + structure-tensor integral images
    def integral(values):
        out = [[0.0] * (w + 1) for _ in range(h + 1)]
        for y in range(h):
            run = 0.0
            for x in range(w):
                run += values[y][x]
                out[y + 1][x + 1] = out[y][x + 1] + run
        return out
    sxx = [[0.0] * w for _ in range(h)]
    sxy = [[0.0] * w for _ in range(h)]
    syy = [[0.0] * w for _ in range(h)]
    for y in range(1, h - 1):
        row, up, down = grid[y], grid[y - 1], grid[y + 1]
        for x in range(1, w - 1):
            ix = (row[x + 1] - row[x - 1]) * 0.5
            iy = (down[x] - up[x]) * 0.5
            sxx[y][x], sxy[y][x], syy[y][x] = ix * ix, ix * iy, iy * iy
    ixx, ixy, iyy = integral(sxx), integral(sxy), integral(syy)
    r = block_radius

    def box(ii, x, y):
        x0, y0 = max(0, x - r), max(0, y - r)
        x1, y1 = min(w, x + r + 1), min(h, y + r + 1)
        return ii[y1][x1] - ii[y0][x1] - ii[y1][x0] + ii[y0][x0]

    scored = []
    best = 0.0
    for y in range(border, h - border):
        for x in range(border, w - border):
            if region is not None and not _point_in_polygon(x, y, region):
                continue
            a, b, c = box(ixx, x, y), box(ixy, x, y), box(iyy, x, y)
            half_tr = (a + c) * 0.5
            disc = math.sqrt(max(0.0, half_tr * half_tr - (a * c - b * b)))
            score = half_tr - disc          # min eigenvalue
            if score > 0:
                scored.append((score, x, y))
                best = max(best, score)
    if not scored or best <= _EPS:
        return []
    threshold = quality * best
    scored.sort(reverse=True)
    accepted = []
    for score, x, y in scored:
        if score < threshold or len(accepted) >= max_features:
            break
        if all((x - f.x) ** 2 + (y - f.y) ** 2 >= min_distance ** 2
               for f in accepted):
            accepted.append(Feature(float(x), float(y), score))
    return accepted


def _pyramid(grid, w, h, levels):
    pyr = [(grid, w, h)]
    for _ in range(levels - 1):
        g, gw, gh = pyr[-1]
        nw, nh = (gw + 1) // 2, (gh + 1) // 2
        if nw < 8 or nh < 8:
            break
        small = []
        for y in range(nh):
            row = []
            for x in range(nw):
                vals = [g[min(2 * y + dy, gh - 1)][min(2 * x + dx, gw - 1)]
                        for dy in (0, 1) for dx in (0, 1)]
                row.append(sum(vals) * 0.25)
            small.append(row)
        pyr.append((small, nw, nh))
    return pyr


def _gradient_pyramid(pyr):
    out = []
    for grid, w, h in pyr:
        gx = [[0.0] * w for _ in range(h)]
        gy = [[0.0] * w for _ in range(h)]
        for y in range(h):
            up, row, down = grid[max(y - 1, 0)], grid[y], grid[min(y + 1, h - 1)]
            for x in range(w):
                gx[y][x] = (row[min(x + 1, w - 1)] - row[max(x - 1, 0)]) * 0.5
                gy[y][x] = (down[x] - up[x]) * 0.5
        out.append((gx, gy))
    return out


def _klt_one(prev_pyr, next_pyr, point, window_radius, iterations,
             prev_grad=None):
    """Pyramidal Lucas-Kanade for one point.  (pos, mean|It|) or None."""
    guess = (0.0, 0.0)                       # displacement, full-res px
    residual = math.inf
    for level in range(len(prev_pyr) - 1, -1, -1):
        scale = 0.5 ** level
        pg, pw, ph = prev_pyr[level]
        ng, nw, nh = next_pyr[level]
        ggx, ggy = prev_grad[level] if prev_grad else (None, None)
        px, py = point[0] * scale, point[1] * scale
        dx, dy = guess[0] * scale, guess[1] * scale
        margin = window_radius + 1   # patch + gradient stencil
        if not (margin <= px <= pw - 1 - margin and
                margin <= py <= ph - 1 - margin):
            if level == 0:
                return None
            continue        # near-edge point: start at a finer level
        # template patch + its gradients (fixed for this level)
        patch = []
        for oy in range(-window_radius, window_radius + 1):
            for ox in range(-window_radius, window_radius + 1):
                v = _sample(pg, pw, ph, px + ox, py + oy)
                if ggx is not None:
                    gx = _sample(ggx, pw, ph, px + ox, py + oy)
                    gy = _sample(ggy, pw, ph, px + ox, py + oy)
                else:
                    gx = (_sample(pg, pw, ph, px + ox + 1, py + oy) -
                          _sample(pg, pw, ph, px + ox - 1, py + oy)) * 0.5
                    gy = (_sample(pg, pw, ph, px + ox, py + oy + 1) -
                          _sample(pg, pw, ph, px + ox, py + oy - 1)) * 0.5
                patch.append((ox, oy, v, gx, gy))
        for _ in range(iterations):
            a00 = a01 = a11 = b0 = b1 = 0.0
            total, count = 0.0, 0
            for ox, oy, v, gx, gy in patch:
                nv = _sample(ng, nw, nh, px + dx + ox, py + dy + oy)
                if nv is None:
                    continue
                it = v - nv
                total += abs(it)
                count += 1
                a00 += gx * gx
                a01 += gx * gy
                a11 += gy * gy
                b0 += gx * it
                b1 += gy * it
            if count < len(patch) * 0.5:
                return None
            residual = total / count
            det = a00 * a11 - a01 * a01
            if abs(det) < 1e-6:              # flat / edge-only patch
                return None
            step_x = (a11 * b0 - a01 * b1) / det
            step_y = (a00 * b1 - a01 * b0) / det
            dx += step_x
            dy += step_y
            if abs(step_x) < 0.01 and abs(step_y) < 0.01:
                break
        guess = (dx / scale, dy / scale)
    return (point[0] + guess[0], point[1] + guess[1]), residual


def klt_track(prev_frame, next_frame, points, *, window_radius=4,
              levels=3, iterations=15, fb_threshold=1.0,
              max_residual=None, frame_size=None):
    """Track points prev->next by pyramidal KLT optical flow.

    Points are (x, y) px (or Feature).  A forward-backward pass rejects
    points that do not return within ``fb_threshold`` px (occlusion /
    drift); status False points keep their best-guess position.
"""
    pts = [_vec(getattr(p, "position", p), 2, "point") for p in points]
    prev = _pyramid(*_to_grid(prev_frame, frame_size), levels)
    nxt = _pyramid(*_to_grid(next_frame, frame_size), levels)
    prev_grad = _gradient_pyramid(prev)
    next_grad = _gradient_pyramid(nxt)
    positions, status, errors, residuals = [], [], [], []
    for i, pt in enumerate(pts):
        got = _klt_one(prev, nxt, pt, window_radius, iterations, prev_grad)
        if got is None:
            positions.append(pt)
            status.append(False)
            errors.append(math.inf)
            residuals.append(math.inf)
            continue
        pos, residual = got
        back = _klt_one(nxt, prev, pos, window_radius, iterations, next_grad)
        fb = math.dist(back[0], pt) if back else math.inf
        ok = fb <= fb_threshold and \
            (max_residual is None or residual <= max_residual)
        positions.append(pos)
        status.append(ok)
        errors.append(fb)
        residuals.append(residual)
    return KLTResult(positions, status, errors, residuals)


def auto_track(frames, *, max_features=100, quality=0.01,
               min_distance=8.0, replenish=True, frame_size=None,
               **klt_kwargs):
    """Detect features in frame 0 and KLT-track them through the clip
    (Blender auto-track).  Lost tracks stay lost; with ``replenish``
    new features are seeded when fewer than half remain alive.
    Returns [MarkerTrack] (names f0, f1, ...)."""
    frames = list(frames)
    if not frames:
        raise ValueError("auto_track needs >= 1 frame")
    tracks, alive = [], {}                   # track index -> position

    def seed(frame_index, avoid):
        feats = detect_features(frames[frame_index],
                                max_features=max_features, quality=quality,
                                min_distance=min_distance,
                                frame_size=frame_size)
        for f in feats:
            if len(alive) >= max_features:
                break
            if any(math.dist(f.position, p) < min_distance for p in avoid):
                continue
            idx = len(tracks)
            points = [TrackPoint(i, None, 0.0, "lost")
                      for i in range(frame_index)]
            points.append(TrackPoint(frame_index, f.position, 1.0, "seed"))
            tracks.append(MarkerTrack(f"f{idx}", points))
            alive[idx] = f.position

    seed(0, [])
    for fi in range(1, len(frames)):
        if alive:
            idxs = sorted(alive)
            result = klt_track(frames[fi - 1], frames[fi],
                               [alive[i] for i in idxs],
                               frame_size=frame_size, **klt_kwargs)
            for idx, pos, ok, err in zip(idxs, result.positions,
                                         result.status, result.errors):
                if ok:
                    tracks[idx].points.append(
                        TrackPoint(fi, pos, 1.0 / (1.0 + err), "tracked"))
                    alive[idx] = pos
                else:
                    tracks[idx].points.append(
                        TrackPoint(fi, None, 0.0, "lost"))
                    del alive[idx]
        if replenish and fi < len(frames) - 1 and \
                len(alive) < max_features // 2:
            seed(fi, list(alive.values()))
        # pad tracks seeded earlier that were not alive this frame
        for track in tracks:
            while len(track.points) < fi + 1:
                track.points.append(
                    TrackPoint(len(track.points), None, 0.0, "lost"))
    return tracks


def warp_points(matrix, points):
    """Apply a 3x3 homography/affine to (x, y) points (None if the
    point maps to infinity)."""
    m = matrix
    out = []
    for p in points:
        x, y = _vec(getattr(p, "position", p), 2, "point")
        w = m[2][0] * x + m[2][1] * y + m[2][2]
        if abs(w) < _EPS:
            out.append(None)
        else:
            out.append(((m[0][0] * x + m[0][1] * y + m[0][2]) / w,
                        (m[1][0] * x + m[1][1] * y + m[1][2]) / w))
    return out


def warp_frame(frame, matrix, *, frame_size=None, fill=0.0):
    """Warp a grayscale frame by a 3x3 matrix (src -> dst), bilinear,
    inverse-mapped.  Returns rows of floats, same size as the input."""
    grid, w, h = _to_grid(frame, frame_size)
    inv = _inv3(tuple(tuple(float(v) for v in row) for row in matrix))
    out = []
    for y in range(h):
        row = []
        for x in range(w):
            sw = inv[2][0] * x + inv[2][1] * y + inv[2][2]
            if abs(sw) < _EPS:
                row.append(float(fill))
                continue
            sx = (inv[0][0] * x + inv[0][1] * y + inv[0][2]) / sw
            sy = (inv[1][0] * x + inv[1][1] * y + inv[1][2]) / sw
            v = _sample(grid, w, h, sx, sy)
            row.append(float(fill) if v is None else v)
        out.append(row)
    return out


def _fit_homography(src, dst):
    s_norm, t_src, _ = _normalizer(src, 2)
    d_norm, _, t_dst_inv = _normalizer(dst, 2)
    rows = []
    for (x, y), (u, v) in zip(s_norm, d_norm):
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
    h = _smallest_eigenvector(rows, 9)
    mat = _mat_mul_rect(_mat_mul_rect(t_dst_inv,
                                      [list(h[0:3]), list(h[3:6]),
                                       list(h[6:9])]), t_src)
    mat = tuple(tuple(row) for row in mat)
    if abs(mat[2][2]) > _EPS:
        mat = _scale_matrix(mat, 1.0 / mat[2][2])
    return _refine_homography(mat, src, dst)


def _refine_homography(mat, src, dst, iterations=25):
    """Gauss-Newton on the 8 free entries (h33 = 1), pixel residuals."""
    if abs(mat[2][2]) < _EPS:
        return mat
    par = [mat[i][j] / mat[2][2] for i in range(3) for j in range(3)][:8]

    def residuals(p):
        m = ((p[0], p[1], p[2]), (p[3], p[4], p[5]), (p[6], p[7], 1.0))
        out = []
        for got, want in zip(warp_points(m, src), dst):
            out += [1e4, 1e4] if got is None else \
                [got[0] - want[0], got[1] - want[1]]
        return out

    res = residuals(par)
    cost = sum(v * v for v in res)
    for _ in range(iterations):
        jac = []
        for j in range(8):
            trial = list(par)
            trial[j] += 1e-7
            r2 = residuals(trial)
            jac.append([(r2[i] - res[i]) / 1e-7 for i in range(len(res))])
        ata = [[sum(jac[a][i] * jac[b][i] for i in range(len(res)))
                for b in range(8)] for a in range(8)]
        atb = [-sum(jac[a][i] * res[i] for i in range(len(res)))
               for a in range(8)]
        for a in range(8):
            ata[a][a] += 1e-12
        try:
            delta = _solve_linear(ata, atb)
        except ValueError:
            break
        trial = [par[i] + delta[i] for i in range(8)]
        trial_res = residuals(trial)
        trial_cost = sum(v * v for v in trial_res)
        if trial_cost >= cost:
            break
        par, res, cost = trial, trial_res, trial_cost
        if max(abs(d) for d in delta) < 1e-12:
            break
    return ((par[0], par[1], par[2]), (par[3], par[4], par[5]),
            (par[6], par[7], 1.0))


def _fit_affine(src, dst):
    rows, rhs = [], []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0])
        rhs.append(u)
        rows.append([0, 0, 0, x, y, 1])
        rhs.append(v)
    ata = [[sum(r[a] * r[b] for r in rows) for b in range(6)]
           for a in range(6)]
    atb = [sum(r[a] * rhs[i] for i, r in enumerate(rows)) for a in range(6)]
    p = _solve_linear(ata, atb)
    return ((p[0], p[1], p[2]), (p[3], p[4], p[5]), (0.0, 0.0, 1.0))


def _fit_similarity(src, dst):
    n = len(src)
    cs = (sum(p[0] for p in src) / n, sum(p[1] for p in src) / n)
    cd = (sum(p[0] for p in dst) / n, sum(p[1] for p in dst) / n)
    num_re = num_im = den = 0.0
    for (x, y), (u, v) in zip(src, dst):
        xs, ys, xd, yd = x - cs[0], y - cs[1], u - cd[0], v - cd[1]
        num_re += xs * xd + ys * yd
        num_im += xs * yd - ys * xd
        den += xs * xs + ys * ys
    if den < _EPS:
        raise ValueError("similarity fit: source points degenerate")
    a, b = num_re / den, num_im / den       # dst = (a+ib) * src + t
    tx = cd[0] - (a * cs[0] - b * cs[1])
    ty = cd[1] - (b * cs[0] + a * cs[1])
    return ((a, -b, tx), (b, a, ty), (0.0, 0.0, 1.0))


def _estimate(src, dst, kind, min_points, fit, ransac,
              ransac_threshold_px, ransac_iterations, seed):
    src = [_vec(getattr(p, "position", p), 2, "src point") for p in src]
    dst = [_vec(getattr(p, "position", p), 2, "dst point") for p in dst]
    if len(src) != len(dst):
        raise ValueError("src/dst length mismatch")
    if len(src) < min_points:
        raise ValueError(f"estimate_{kind} needs >= {min_points} points, "
                         f"got {len(src)}")

    def errors(mat):
        return [math.inf if got is None else math.dist(got, want)
                for got, want in zip(warp_points(mat, src), dst)]

    if not ransac or len(src) <= min_points + 2:
        mat = fit(src, dst)
        errs = errors(mat)
        return TransformResult(mat, list(range(len(src))), _rmse(errs), kind)
    rng = random.Random(seed)
    best = []
    for _ in range(ransac_iterations):
        idx = rng.sample(range(len(src)), min_points)
        try:
            mat = fit([src[i] for i in idx], [dst[i] for i in idx])
        except ValueError:
            continue
        inliers = [i for i, e in enumerate(errors(mat))
                   if e <= ransac_threshold_px]
        if len(inliers) > len(best):
            best = inliers
            if len(best) == len(src):
                break
    if len(best) < min_points:
        raise ValueError(f"estimate_{kind}: RANSAC found no consistent "
                         f"transform (best {len(best)} inliers)")
    for _ in range(3):                       # refit + recount (LO-RANSAC)
        mat = fit([src[i] for i in best], [dst[i] for i in best])
        recount = [i for i, e in enumerate(errors(mat))
                   if e <= ransac_threshold_px]
        if len(recount) <= len(best):
            break
        best = recount
    mat = fit([src[i] for i in best], [dst[i] for i in best])
    errs = errors(mat)
    return TransformResult(mat, best,
                           _rmse([errs[i] for i in best]), kind)


def estimate_homography(src, dst, *, ransac=True,
                        ransac_threshold_px=3.0, ransac_iterations=300,
                        seed=1):
    """Homography src->dst from >=4 point pairs (normalized DLT +
    Gauss-Newton, RANSAC outlier rejection).  -> TransformResult."""
    return _estimate(src, dst, "homography", 4, _fit_homography, ransac,
                     ransac_threshold_px, ransac_iterations, seed)


def estimate_affine(src, dst, *, ransac=True, ransac_threshold_px=3.0,
                    ransac_iterations=300, seed=1):
    """Affine src->dst from >=3 point pairs.  -> TransformResult."""
    return _estimate(src, dst, "affine", 3, _fit_affine, ransac,
                     ransac_threshold_px, ransac_iterations, seed)


def estimate_similarity(src, dst, *, ransac=True,
                        ransac_threshold_px=3.0, ransac_iterations=300,
                        seed=1):
    """Similarity (rotation+uniform scale+translation) src->dst from
    >=2 point pairs -- the stabilization motion model."""
    return _estimate(src, dst, "similarity", 2, _fit_similarity, ransac,
                     ransac_threshold_px, ransac_iterations, seed)


def track_planar(frames, corners, *, max_features=80, min_features=12,
                 quality=0.01, min_distance=6.0, frame_size=None,
                 **klt_kwargs):
    """Planar tracking (Blender plane track / screen replacement):
    auto-detect features inside the frame-0 quad ``corners`` (4 points),
    KLT-track them frame to frame, fit a RANSAC homography from frame 0
    each frame and warp the quad.  Frames that lose the plane report
    corners None.  -> PlanarTrack."""
    frames = list(frames)
    quad = [_vec(c, 2, "corner") for c in corners]
    if len(quad) != 4:
        raise ValueError("track_planar needs exactly 4 corners")
    if not frames:
        raise ValueError("track_planar needs >= 1 frame")
    feats = detect_features(frames[0], max_features=max_features,
                            quality=quality, min_distance=min_distance,
                            region=quad, frame_size=frame_size)
    if len(feats) < min_features:
        raise ValueError(f"only {len(feats)} features inside the quad "
                         f"(need {min_features}) -- more texture or a "
                         f"bigger quad")
    origin = [f.position for f in feats]     # frame-0 positions
    current = list(origin)
    alive = list(range(len(origin)))
    identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    out = PlanarTrack([list(quad)], [identity], [len(alive)], [0.0])
    for fi in range(1, len(frames)):
        if len(alive) >= 4:
            result = klt_track(frames[fi - 1], frames[fi],
                               [current[i] for i in alive],
                               frame_size=frame_size, **klt_kwargs)
            kept = []
            for idx, pos, ok in zip(alive, result.positions, result.status):
                if ok:
                    current[idx] = pos
                    kept.append(idx)
            alive = kept
        if len(alive) < 8:
            out.corners.append(None)
            out.homographies.append(None)
            out.inliers.append(len(alive))
            out.rmse_px.append(None)
            continue
        try:
            est = estimate_homography([origin[i] for i in alive],
                                      [current[i] for i in alive])
        except ValueError:
            out.corners.append(None)
            out.homographies.append(None)
            out.inliers.append(len(alive))
            out.rmse_px.append(None)
            continue
        alive = [alive[i] for i in est.inliers]   # prune to inliers
        out.corners.append(warp_points(est.matrix, quad))
        out.homographies.append(est.matrix)
        out.inliers.append(len(est.inliers))
        out.rmse_px.append(est.rmse_px)
    return out


def _similarity_params(mat):
    a, b = mat[0][0], mat[1][0]
    return (mat[0][2], mat[1][2], math.atan2(b, a),
            math.log(max(math.hypot(a, b), _EPS)))


def _similarity_matrix(params):
    x, y, angle, log_scale = params
    s = math.exp(log_scale)
    c, sn = s * math.cos(angle), s * math.sin(angle)
    return ((c, -sn, x), (sn, c, y), (0.0, 0.0, 1.0))


def _compose_similarity(outer, inner):
    """Params of outer . inner (apply inner first)."""
    return _similarity_params(_mat_mul(_similarity_matrix(outer),
                                       _similarity_matrix(inner)))


def _jitter(trajectory):
    if len(trajectory) < 3:
        return 0.0
    vals = [math.hypot(trajectory[i + 1][0] - 2 * trajectory[i][0] +
                       trajectory[i - 1][0],
                       trajectory[i + 1][1] - 2 * trajectory[i][1] +
                       trajectory[i - 1][1])
            for i in range(1, len(trajectory) - 1)]
    return sum(vals) / len(vals)


def smooth_trajectory(trajectory, window=15):
    """Centred moving-average smoothing of (x, y, angle, log_scale)
    trajectory params; edges use the available window."""
    if window < 1 or window % 2 == 0:
        raise ValueError("window must be a positive odd number")
    half, out = window // 2, []
    for i in range(len(trajectory)):
        near = trajectory[max(0, i - half):i + half + 1]
        out.append(tuple(sum(p[d] for p in near) / len(near)
                         for d in range(4)))
    return out


def stabilize(frames, *, smoothing_window=15, max_features=60,
              quality=0.01, min_distance=8.0, warp=False,
              frame_size=None, **klt_kwargs):
    """Video stabilization: auto-detect + KLT between consecutive
    frames, RANSAC similarity motion per pair, smooth the cumulative
    camera path, and return per-frame correction warps (plus warped
    frames with ``warp=True``).  Assumes a mostly-static scene / distant
    background -- a dominant moving subject will be followed instead.
    -> StabilizationResult with jitter before/after."""
    frames = list(frames)
    if len(frames) < 2:
        raise ValueError("stabilize needs >= 2 frames")
    trajectory = [(0.0, 0.0, 0.0, 0.0)]
    inliers = []
    for fi in range(1, len(frames)):
        feats = detect_features(frames[fi - 1], max_features=max_features,
                                quality=quality, min_distance=min_distance,
                                frame_size=frame_size)
        if len(feats) < 4:
            raise ValueError(f"frame {fi - 1}: only {len(feats)} features "
                             f"-- cannot estimate camera motion")
        result = klt_track(frames[fi - 1], frames[fi],
                           [f.position for f in feats],
                           frame_size=frame_size, **klt_kwargs)
        src = [feats[i].position for i, ok in enumerate(result.status) if ok]
        dst = [result.positions[i]
               for i, ok in enumerate(result.status) if ok]
        if len(src) < 4:
            raise ValueError(f"frame {fi}: only {len(src)} tracks survived")
        est = estimate_similarity(src, dst)
        inliers.append(len(est.inliers))
        # cumulative scene motion M_f = step_f . M_{f-1}; the camera
        # path is its inverse, same jitter magnitude
        step = _similarity_params(est.matrix)
        trajectory.append(_compose_similarity(step, trajectory[-1]))
    smoothed = smooth_trajectory(trajectory, smoothing_window)
    corrections = []
    for actual, smooth in zip(trajectory, smoothed):
        # content in frame f sits at M_f(p0); warp it to S_f(p0), the
        # smoothed path: correction = S_f . M_f^-1
        corrections.append(_mat_mul(_similarity_matrix(smooth),
                                    _inv3(_similarity_matrix(actual))))
    out = StabilizationResult(corrections, trajectory, smoothed,
                              _jitter(trajectory), _jitter(smoothed),
                              [], inliers)
    if warp:
        out.frames = [warp_frame(frame, corr, frame_size=frame_size)
                      for frame, corr in zip(frames, corrections)]
    return out



# ------------------------------------------------- matchmove: two-view SfM
# Blender's Movie Clip "Solve Camera" works from 2D tracks alone, with no
# known 3D points: an essential-matrix two-view bootstrap, incremental
# PnP registration of the remaining frames, triangulation, and a sparse
# Levenberg-Marquardt bundle adjustment (Schur complement) that can also
# refine shared focal / principal point / k1,k2,p1,p2.  The reconstruction
# is up to a similarity (gauge: first keyframe at the origin, baseline of
# the bootstrap pair = 1) until set_scale()/orient_reconstruction() pin it
# to metres and a floor -- exactly Blender's Set Scale / Set Floor / axes.

def _svd3(m):
    """SVD of a 3x3 matrix: returns (U, sigmas_desc, V) with m = U diag V^T.
    U/V are tuples of rows; columns are the singular vectors."""
    mtm = _mat_mul(_transpose(m), m)
    vals, vecs = _jacobi_eigen(mtm)
    order = sorted(range(3), key=lambda i: -vals[i])
    sigmas = [math.sqrt(max(vals[i], 0.0)) for i in order]
    v_cols = [vecs[i] for i in order]
    u_cols = []
    for i in range(3):
        # Relative threshold: an essential matrix has sigma3 = 0 in
        # exact arithmetic but ~1e-9 after projection; dividing by it
        # would produce a garbage (near-zero) third column of U.
        if sigmas[i] > max(1e-12, 1e-8 * sigmas[0]):
            u_cols.append(_unit(_scale(_mat_vec(m, v_cols[i]),
                                       1.0 / sigmas[i])))
        else:
            u_cols.append(None)
    if u_cols[2] is None and u_cols[0] is not None and u_cols[1] is not None:
        u_cols[2] = _cross(u_cols[0], u_cols[1])
    if u_cols[1] is None:            # rank <= 1: complete arbitrarily
        helper = (1.0, 0.0, 0.0) if abs(u_cols[0][0]) < 0.9 else (0.0, 1.0, 0.0)
        u_cols[1] = _unit(_cross(u_cols[0], helper))
        u_cols[2] = _cross(u_cols[0], u_cols[1])
    # rows-of-matrix form: U[i][j] = u_cols[j][i]
    u = tuple(tuple(u_cols[j][i] for j in range(3)) for i in range(3))
    v = tuple(tuple(v_cols[j][i] for j in range(3)) for i in range(3))
    return u, sigmas, v


def _kabsch_rotation(src, dst, weights=None):
    """Rotation R minimising |R src_i - dst_i| (centred point sets)."""
    h = [[0.0] * 3 for _ in range(3)]
    for i, (a, b) in enumerate(zip(src, dst)):
        w = 1.0 if weights is None else weights[i]
        for r in range(3):
            for c in range(3):
                h[r][c] += w * a[r] * b[c]
    u, _, v = _svd3(tuple(tuple(row) for row in h))
    # R = V diag(1,1,det(V U^T)) U^T
    d = 1.0 if _det3(_mat_mul(v, _transpose(u))) >= 0 else -1.0
    corr = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, d))
    return _mat_mul(_mat_mul(v, corr), _transpose(u))


def align_similarity(src, dst, with_scale=True):
    """Umeyama similarity aligning src onto dst: dst ~= scale*R*src + t.
    Returns (scale, R, t, rmse).  Used to score a reconstruction against
    ground truth and to register it onto surveyed points."""
    a = [_vec(p, 3, "src") for p in src]
    b = [_vec(p, 3, "dst") for p in dst]
    if len(a) != len(b) or len(a) < 3:
        raise ValueError("align_similarity needs >= 3 matched points")
    n = len(a)
    ca = tuple(sum(p[i] for p in a) / n for i in range(3))
    cb = tuple(sum(p[i] for p in b) / n for i in range(3))
    ac = [_sub(p, ca) for p in a]
    bc = [_sub(p, cb) for p in b]
    r = _kabsch_rotation(ac, bc)
    var_a = sum(_dot(p, p) for p in ac) / n
    if var_a < _EPS:
        raise ValueError("src points are degenerate")
    scale = (sum(_dot(bc[i], _mat_vec(r, ac[i])) for i in range(n))
             / (n * var_a)) if with_scale else 1.0
    t = _sub(cb, _scale(_mat_vec(r, ca), scale))
    rmse = math.sqrt(sum(_norm(_sub(_add(_scale(_mat_vec(r, a[i]), scale),
                                         t), b[i])) ** 2
                         for i in range(n)) / n)
    return scale, r, t, rmse


def intrinsics_from_focal_mm(focal_mm, sensor_width_mm, width, height,
                             sensor_height_mm=None):
    """Intrinsics from a physical lens: fx = focal/sensor_width * width.
    E.g. 24mm on full-frame (36mm) at 1920x1080.  Principal point centred;
    refine it in bundle adjustment if the lens is decentered."""
    focal_mm = _finite(focal_mm, "focal_mm")
    sensor_width_mm = _finite(sensor_width_mm, "sensor_width_mm")
    if focal_mm <= 0 or sensor_width_mm <= 0 or width <= 0 or height <= 0:
        raise ValueError("focal/sensor/image size must be positive")
    fx = focal_mm / sensor_width_mm * width
    fy = (focal_mm / sensor_height_mm * height
          if sensor_height_mm else fx)
    return Intrinsics(fx, fy, width / 2, height / 2, int(width), int(height))


def _bearings(points2d, intrinsics):
    """Pixel points -> normalized bearing vectors (x, y, 1), undistorted."""
    k = intrinsics
    return [((u - k.cx) / k.fx, (v - k.cy) / k.fy, 1.0)
            for u, v in undistort_points(points2d, k)]


def _essential_from_bearings(b1, b2, weights=None):
    """Normalized 8-point essential matrix, projected to the manifold."""
    def norm_transform(bs):
        n = len(bs)
        cx = sum(b[0] for b in bs) / n
        cy = sum(b[1] for b in bs) / n
        mean_d = sum(math.hypot(b[0] - cx, b[1] - cy) for b in bs) / n
        if mean_d < _EPS:
            raise ValueError("bearings are degenerate")
        s = math.sqrt(2.0) / mean_d
        return s, cx, cy
    s1, cx1, cy1 = norm_transform(b1)
    s2, cx2, cy2 = norm_transform(b2)
    rows = []
    for n, (a, b) in enumerate(zip(b1, b2)):
        x1 = (s1 * (a[0] - cx1), s1 * (a[1] - cy1), 1.0)
        x2 = (s2 * (b[0] - cx2), s2 * (b[1] - cy2), 1.0)
        w = 1.0 if weights is None else weights[n]
        rows.append([w * x2[i] * x1[j] for i in range(3) for j in range(3)])
    h = _smallest_eigenvector(rows, 9)
    e_hat = tuple(tuple(h[3 * i:3 * i + 3]) for i in range(3))
    t1 = ((s1, 0.0, -s1 * cx1), (0.0, s1, -s1 * cy1), (0.0, 0.0, 1.0))
    t2 = ((s2, 0.0, -s2 * cx2), (0.0, s2, -s2 * cy2), (0.0, 0.0, 1.0))
    e = _mat_mul(_mat_mul(_transpose(t2), e_hat), t1)
    # project: singular values -> (1, 1, 0)
    u, sig, v = _svd3(e)
    if sig[0] < _EPS:
        raise ValueError("degenerate essential matrix")
    diag = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0))
    return _mat_mul(_mat_mul(u, diag), _transpose(v))


def _sampson_errors_px(essential, b1, b2, intrinsics):
    """First-order geometric (Sampson) epipolar error, in pixels."""
    f = math.sqrt(intrinsics.fx * intrinsics.fy)
    et = _transpose(essential)
    out = []
    for a, b in zip(b1, b2):
        ea = _mat_vec(essential, a)
        etb = _mat_vec(et, b)
        denom = math.sqrt(ea[0] ** 2 + ea[1] ** 2 + etb[0] ** 2 + etb[1] ** 2)
        out.append(abs(_dot(b, ea)) / denom * f if denom > _EPS
                   else math.inf)
    return out


def _refine_essential_sampson(e, b1, b2, inliers, intrinsics):
    """Geometric refinement of an essential matrix: LM over rotation +
    translation direction minimising signed Sampson error.  The plain
    algebraic 8-point fit is badly biased at narrow FOV (Sampson RMSE
    many times the marker noise); this brings E to the geometric
    optimum.  All 4 decompositions share the same E up to sign, so any
    candidate seeds the same refinement."""
    if len(inliers) < 8:
        return e
    sub1 = [b1[i] for i in inliers]
    sub2 = [b2[i] for i in inliers]
    rotation0, translation0 = decompose_essential(e)[0]
    helper = (1.0, 0.0, 0.0) if abs(translation0[0]) < 0.9 \
        else (0.0, 1.0, 0.0)
    tangent_u = _unit(_cross(translation0, helper))
    tangent_v = _cross(translation0, tangent_u)
    focal = math.sqrt(intrinsics.fx * intrinsics.fy)

    def residuals(params):
        rotation = _mat_mul(_rodrigues(tuple(params[:3])), rotation0)
        translation = _unit(_add(
            translation0,
            _add(_scale(tangent_u, params[3]),
                 _scale(tangent_v, params[4]))))
        skew = ((0.0, -translation[2], translation[1]),
                (translation[2], 0.0, -translation[0]),
                (-translation[1], translation[0], 0.0))
        e_trial = _mat_mul(skew, rotation)
        et = _transpose(e_trial)
        out = []
        for a, b in zip(sub1, sub2):
            ea = _mat_vec(e_trial, a)
            etb = _mat_vec(et, b)
            denom = math.sqrt(ea[0] ** 2 + ea[1] ** 2
                              + etb[0] ** 2 + etb[1] ** 2)
            out.append(focal * _dot(b, ea) / denom if denom > _EPS
                       else 1e4)
        return out

    params = _lm_numeric([0.0] * 5, residuals, iterations=30,
                         robust_px=2.0, paired=False)
    rotation = _mat_mul(_rodrigues(tuple(params[:3])), rotation0)
    translation = _unit(_add(
        translation0,
        _add(_scale(tangent_u, params[3]),
             _scale(tangent_v, params[4]))))
    skew = ((0.0, -translation[2], translation[1]),
            (translation[2], 0.0, -translation[0]),
            (-translation[1], translation[0], 0.0))
    return _mat_mul(skew, rotation)


def estimate_essential(points1, points2, intrinsics, *, ransac=True,
                       ransac_threshold_px=1.5, ransac_iterations=400,
                       seed=1):
    """Essential matrix from matched 2D points (same intrinsics both views).
    Returns (E, inlier_indices, sampson_rmse_px_on_inliers)."""
    if len(points1) != len(points2) or len(points1) < 8:
        raise ValueError("estimate_essential needs >= 8 matched points")
    b1 = _bearings(points1, intrinsics)
    b2 = _bearings(points2, intrinsics)
    n = len(b1)
    if not ransac or n == 8:
        e = _essential_from_bearings(b1, b2)
        e = _refine_essential_sampson(e, b1, b2, list(range(n)), intrinsics)
        errs = _sampson_errors_px(e, b1, b2, intrinsics)
        return e, list(range(n)), _rmse(errs)
    rng = random.Random(seed)
    best, best_cost = [], math.inf
    # Non-minimal samples: an 8-point sample amplifies marker noise
    # badly at narrow FOV; 16-24 points is far stabler and still
    # rejects outliers at realistic rates.  MSAC scoring (truncated
    # quadratic) rather than raw inlier count: a wrong essential matrix
    # can put many points just inside the threshold.
    sample_n = max(8, min(24, n // 2))
    cap = ransac_threshold_px ** 2
    for _ in range(ransac_iterations):
        idx = rng.sample(range(n), sample_n)
        try:
            e = _essential_from_bearings([b1[i] for i in idx],
                                         [b2[i] for i in idx])
        except ValueError:
            continue
        errs = _sampson_errors_px(e, b1, b2, intrinsics)
        cost = sum(min(err * err, cap) for err in errs)
        if cost < best_cost:
            best_cost = cost
            best = [i for i, err in enumerate(errs)
                    if err <= ransac_threshold_px]
    if len(best) < 8:
        raise ValueError(f"essential RANSAC found only {len(best)} inliers "
                         "-- tracks may be pure rotation / planar / wrong")
    e = None
    for _ in range(3):               # refit on inliers, recount (LO-RANSAC)
        e = _essential_from_bearings([b1[i] for i in best],
                                     [b2[i] for i in best])
        errs = _sampson_errors_px(e, b1, b2, intrinsics)
        recount = [i for i, err in enumerate(errs)
                   if err <= ransac_threshold_px]
        if len(recount) <= len(best):
            break
        best = recount
    e = _refine_essential_sampson(e, b1, b2, best, intrinsics)
    errs = _sampson_errors_px(e, b1, b2, intrinsics)
    recount = [i for i, err in enumerate(errs)
               if err <= ransac_threshold_px]
    if len(recount) >= 8:
        best = recount
    return e, best, _rmse([errs[i] for i in best])


@dataclass
class RelativePose:
    """Camera 2 relative to camera 1: X_cam2 = rotation @ X_cam1 +
    translation, with |translation| = 1 (scale is unobservable)."""
    rotation: tuple
    translation: tuple
    essential: tuple
    inliers: list = field(default_factory=list)
    rmse_px: float = 0.0            # Sampson error on inliers
    cheirality: float = 0.0         # fraction of inliers in front of both
    parallax_deg: float = 0.0       # median triangulation angle

    def second_pose(self, first_pose, scale=1.0, intrinsics=None):
        """World pose of camera 2 given camera 1's world pose and the
        baseline length ``scale`` in metres."""
        r2 = _mat_mul(self.rotation, first_pose.rotation)
        c2 = _sub(first_pose.position,
                  _mat_vec(_transpose(r2), _scale(self.translation, scale)))
        return CameraPose(c2, r2,
                          intrinsics or first_pose.intrinsics)

    def summary(self):
        return {"translation": [round(v, 4) for v in self.translation],
                "inliers": len(self.inliers),
                "rmse_px": round(self.rmse_px, 4),
                "cheirality": round(self.cheirality, 3),
                "parallax_deg": round(self.parallax_deg, 2)}


def decompose_essential(essential):
    """The 4 (rotation, translation) candidates of an essential matrix;
    exactly one puts the scene in front of both cameras."""
    u, _, v = _svd3(essential)
    # force proper rotations (third singular value is 0, so flipping the
    # third column of U or V does not change E)
    if _det3(u) < 0:
        u = tuple(tuple(-x if j == 2 else x for j, x in enumerate(row))
                  for row in u)
    if _det3(v) < 0:
        v = tuple(tuple(-x if j == 2 else x for j, x in enumerate(row))
                  for row in v)
    w = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    r1 = _orthogonalize(_mat_mul(_mat_mul(u, w), _transpose(v)))
    r2 = _orthogonalize(_mat_mul(_mat_mul(u, _transpose(w)),
                                 _transpose(v)))
    t = _unit((u[0][2], u[1][2], u[2][2]))
    return [(r1, t), (r1, _scale(t, -1.0)),
            (r2, t), (r2, _scale(t, -1.0))]


def recover_relative_pose(points1, points2, intrinsics, **kwargs):
    """Relative camera motion from matched 2D points alone (no 3D known).
    The cheirality check picks the one of 4 decompositions with the scene
    in front of both cameras, then two-view bundle adjustment refines it.
    If that lands in a poor local optimum (high Sampson RMSE or scene
    behind a camera) it retries with different RANSAC seeds and keeps
    the best.  kwargs go to estimate_essential."""
    seed = kwargs.pop("seed", 1)
    best = None
    for attempt in range(4):
        try:
            rel = _recover_relative_once(points1, points2, intrinsics,
                                         seed=seed + attempt, **kwargs)
        except ValueError:
            if best is None and attempt == 3:
                raise
            continue
        quality = (len(rel.inliers) * rel.cheirality
                   / (1.0 + rel.rmse_px))
        if best is None or quality > best[0]:
            best = (quality, rel)
        if rel.rmse_px <= 1.0 and rel.cheirality >= 0.95:
            break
    return best[1]


def _recover_relative_once(points1, points2, intrinsics, **kwargs):
    e, inliers, rmse = estimate_essential(points1, points2, intrinsics,
                                          **kwargs)
    k = intrinsics
    cam1 = CameraPose((0.0, 0.0, 0.0),
                      ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), k)
    sample = inliers[::max(1, len(inliers) // 80)][:80]
    best = None
    for rotation, translation in decompose_essential(e):
        rel = RelativePose(rotation, translation, e)
        cam2 = rel.second_pose(cam1, 1.0, k)
        front, angles = 0, []
        for i in sample:
            try:
                point, _ = triangulate([(cam1, k, points1[i]),
                                        (cam2, k, points2[i])], refine=False)
            except ValueError:
                continue
            x2 = _add(_mat_vec(rotation, point), translation)
            if point[2] > 0 and x2[2] > 0:
                front += 1
                ray1 = _unit(_sub(point, cam1.position))
                ray2 = _unit(_sub(point, cam2.position))
                angles.append(math.degrees(math.acos(
                    max(-1.0, min(1.0, _dot(ray1, ray2))))))
        if best is None or front > best[0]:
            best = (front, rotation, translation, angles)
    front, rotation, translation, angles = best
    # Refine by two-view bundle adjustment: triangulate inliers, then
    # sparse-LM over camera 2 + points (camera 1 and baseline fixed).
    # This is what makes the bootstrap survive real marker noise.
    threshold = kwargs.get("ransac_threshold_px", 1.5)
    rel = RelativePose(rotation, translation, e)
    cam2 = rel.second_pose(cam1, 1.0, k)
    tri_idx, tri_pts = [], []
    for i in inliers:
        try:
            point, err = triangulate([(cam1, k, points1[i]),
                                      (cam2, k, points2[i])])
        except ValueError:
            continue
        if err <= max(4.0, 3 * threshold) and point[2] > 0 and \
                cam2.to_camera(point)[2] > 0:
            tri_idx.append(i)
            tri_pts.append(point)
    if len(tri_pts) >= 8:
        sub_obs = [[points1[i] for i in tri_idx],
                   [points2[i] for i in tri_idx]]
        result = bundle_adjust_sparse(
            [cam1, cam2], tri_pts, sub_obs, k, robust_px=max(2.0, threshold),
            iterations=25, fix_first_camera=True, fix_scale=True)
        cam2 = result.cameras[1]
        rotation = cam2.rotation
        translation = _unit(_mat_vec(rotation,
                                     _sub(cam1.position, cam2.position)))
        skew_t = ((0.0, -translation[2], translation[1]),
                  (translation[2], 0.0, -translation[0]),
                  (-translation[1], translation[0], 0.0))
        e = _mat_mul(skew_t, rotation)
        errs = _sampson_errors_px(e, _bearings(points1, k),
                                  _bearings(points2, k), k)
        inliers = [i for i, err in enumerate(errs) if err <= threshold]
        if len(inliers) >= 8:
            rmse = _rmse([errs[i] for i in inliers])
        front, angles = 0, []
        for i, point in zip(tri_idx, result.points):
            if point[2] > 0 and cam2.to_camera(point)[2] > 0:
                front += 1
                ray1 = _unit(_sub(point, cam1.position))
                ray2 = _unit(_sub(point, cam2.position))
                angles.append(math.degrees(math.acos(
                    max(-1.0, min(1.0, _dot(ray1, ray2))))))
        sample = tri_idx
    angles.sort()
    return RelativePose(
        rotation, translation, e, inliers, rmse,
        front / len(sample) if sample else 0.0,
        angles[len(angles) // 2] if angles else 0.0)


# ------------------------------------------- sparse bundle adjustment (LM)
def _projection_jacobian(pose, point, intrinsics):
    """Project one point; return (uv, J_cam, J_point, J_intrinsics) with
    analytic derivatives.  Camera params are a local increment
    (dw, dt): R <- exp(dw) R, t <- exp(dw) t + dt.  Intrinsics derivative
    keys: log_fx, log_fy, cx, cy, k1, k2, p1, p2.  uv None if behind."""
    k = intrinsics
    xc, yc, zc = pose.to_camera(point)
    if zc <= _EPS:
        return None, None, None, None
    x, y = xc / zc, yc / zc
    r2 = x * x + y * y
    s = 1 + k.k1 * r2 + k.k2 * r2 * r2
    xd, yd = _distort_normalized(x, y, k)
    uv = (k.cx + k.fx * xd, k.cy + k.fy * yd)
    a = k.k1 + 2 * k.k2 * r2
    dxd_dx = s + 2 * x * x * a + 2 * k.p1 * y + 6 * k.p2 * x
    dxd_dy = 2 * x * y * a + 2 * k.p1 * x + 2 * k.p2 * y
    dyd_dy = s + 2 * y * y * a + 6 * k.p1 * y + 2 * k.p2 * x
    # d(uv)/d(x,y), then d(x,y)/dXc
    j_xy = ((k.fx * dxd_dx, k.fx * dxd_dy), (k.fy * dxd_dy, k.fy * dyd_dy))
    inv_z = 1.0 / zc
    j_xc = tuple((j_xy[i][0] * inv_z, j_xy[i][1] * inv_z,
                   -(j_xy[i][0] * x + j_xy[i][1] * y) * inv_z)
                  for i in range(2))
    # dXc/ddw = -[Xc]x ; dXc/ddt = I
    neg_skew = ((0.0, zc, -yc), (-zc, 0.0, xc), (yc, -xc, 0.0))
    j_cam = []
    for i in range(2):
        rot = [sum(j_xc[i][m] * neg_skew[m][j] for m in range(3))
               for j in range(3)]
        j_cam.append(tuple(rot) + j_xc[i])
    r = pose.rotation
    j_point = [tuple(sum(j_xc[i][m] * r[m][j] for m in range(3))
                     for j in range(3)) for i in range(2)]
    j_intr = {
        "log_fx": (k.fx * xd, 0.0), "log_fy": (0.0, k.fy * yd),
        "cx": (1.0, 0.0), "cy": (0.0, 1.0),
        "k1": (k.fx * x * r2, k.fy * y * r2),
        "k2": (k.fx * x * r2 * r2, k.fy * y * r2 * r2),
        "p1": (k.fx * 2 * x * y, k.fy * (r2 + 2 * y * y)),
        "p2": (k.fx * (r2 + 2 * x * x), k.fy * 2 * x * y),
    }
    return uv, tuple(j_cam), tuple(j_point), j_intr


def _solve_spd(a, b):
    """Cholesky solve of a symmetric positive-definite system."""
    n = len(b)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        li, ai = lower[i], a[i]
        for j in range(i + 1):
            lj = lower[j]
            s = ai[j] - sum(li[m] * lj[m] for m in range(j))
            if i == j:
                if s <= 0:
                    raise ValueError("not positive definite")
                li[j] = math.sqrt(s)
            else:
                li[j] = s / lj[j]
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(lower[i][m] * y[m] for m in range(i))) \
            / lower[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(lower[m][i] * x[m] for m in range(i + 1, n))) \
            / lower[i][i]
    return x


@dataclass
class BundleResult:
    cameras: list                 # [CameraPose], shared intrinsics attached
    points: list                  # [(x, y, z)]
    intrinsics: Intrinsics
    rmse_before_px: float
    rmse_after_px: float
    iterations: int = 0
    observations: int = 0

    def summary(self):
        return {"cameras": len(self.cameras), "points": len(self.points),
                "observations": self.observations,
                "rmse_before_px": round(self.rmse_before_px, 4),
                "rmse_after_px": round(self.rmse_after_px, 4),
                "fx": round(self.intrinsics.fx, 2),
                "fy": round(self.intrinsics.fy, 2),
                "k1": round(self.intrinsics.k1, 5),
                "iterations": self.iterations}


def _intrinsics_param_names(refine_focal, refine_principal,
                            refine_distortion):
    names = []
    if refine_focal == "single":
        names.append("log_f")
    elif refine_focal:
        names += ["log_fx", "log_fy"]
    if refine_principal:
        names += ["cx", "cy"]
    if refine_distortion is True:
        names += ["k1", "k2", "p1", "p2"]
    elif refine_distortion:
        names += [n for n in refine_distortion
                  if n in ("k1", "k2", "p1", "p2")]
    return names


def _apply_intrinsics_delta(k, names, delta):
    vals = {"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy,
            "k1": k.k1, "k2": k.k2, "p1": k.p1, "p2": k.p2}
    for name, d in zip(names, delta):
        if name == "log_f":
            vals["fx"] *= math.exp(d)
            vals["fy"] *= math.exp(d)
        elif name == "log_fx":
            vals["fx"] *= math.exp(d)
        elif name == "log_fy":
            vals["fy"] *= math.exp(d)
        else:
            vals[name] += d
    return Intrinsics(vals["fx"], vals["fy"], vals["cx"], vals["cy"],
                      k.width, k.height, vals["k1"], vals["k2"],
                      vals["p1"], vals["p2"])


def bundle_adjust_sparse(cameras, points, observations, intrinsics=None,
                         *, refine_focal=False, refine_principal=False,
                         refine_distortion=False, weights=None,
                         robust_px=4.0, iterations=30,
                         fix_first_camera=True, fix_scale=False,
                         fix_positions=False, intrinsics_prior=1.0):
    """Sparse LM bundle adjustment (Schur complement, analytic Jacobian).

    One shared intrinsics for all cameras -- focal, principal point and
    k1/k2/p1/p2 can be refined jointly with cameras and points, as in
    Blender's Refine Focal Length / Refine Optical Center / distortion.
    ``observations[cam][point]`` is (x, y) px or None; ``weights`` are
    per-point track weights.  Huber-robust.  Camera 0 is held fixed
    (gauge); ``fix_scale=True`` also pins the cam0-cam1 baseline, which a
    from-tracks reconstruction needs.  ``fix_positions=True`` refines
    rotation only (tripod).  Returns BundleResult."""
    poses = [c.pose if isinstance(c, CameraSolve) else c for c in cameras]
    k = intrinsics or (poses[0].intrinsics if poses else None)
    if k is None:
        raise ValueError("bundle_adjust_sparse needs intrinsics")
    pts = [_vec(p, 3, "point3d") for p in points]
    if len(observations) != len(poses) or \
            any(len(o) != len(pts) for o in observations):
        raise ValueError("observations must be [camera][point]")
    obs = [[_vec(uv, 2, "observation") if uv is not None else None
            for uv in row] for row in observations]
    track_w = [1.0] * len(pts) if weights is None else \
        [max(0.0, _finite(w, "weight")) for w in weights]
    if len(track_w) != len(pts):
        raise ValueError("weights must be per-point")
    intr_names = _intrinsics_param_names(refine_focal, refine_principal,
                                         refine_distortion)
    k_initial = k
    n_obs_total = sum(uv is not None for row in obs for uv in row)
    prior_sigmas = {"log_f": 0.25, "log_fx": 0.25, "log_fy": 0.25,
                    "cx": 15.0, "cy": 15.0, "k1": 0.3, "k2": 0.3,
                    "p1": 0.05, "p2": 0.05}
    prior_weight = intrinsics_prior * 0.075 * math.sqrt(max(1, n_obs_total))

    def intrinsics_offsets(k_):
        vals = {"log_f": math.log(k_.fx / k_initial.fx),
                "log_fx": math.log(k_.fx / k_initial.fx),
                "log_fy": math.log(k_.fy / k_initial.fy),
                "cx": k_.cx - k_initial.cx, "cy": k_.cy - k_initial.cy,
                "k1": k_.k1 - k_initial.k1, "k2": k_.k2 - k_initial.k2,
                "p1": k_.p1 - k_initial.p1, "p2": k_.p2 - k_initial.p2}
        return [vals[name] for name in intr_names]
    cam_block = 3 if fix_positions else 6
    offsets, cursor = [], 0
    for ci in range(len(poses)):
        if ci == 0 and fix_first_camera:
            offsets.append(-1)
        else:
            offsets.append(cursor)
            cursor += cam_block
    intr_offset = cursor
    n_red = cursor + len(intr_names)
    baseline0 = _norm(_sub(poses[1].position, poses[0].position)) \
        if fix_scale and len(poses) > 1 else 0.0

    def cost_and_rmse(poses_, pts_, k_):
        total, sq, count = 0.0, 0.0, 0
        for ci, pose in enumerate(poses_):
            rot, pos = pose.rotation, pose.position
            for pi, uv in enumerate(obs[ci]):
                if uv is None:
                    continue
                count += 1
                dx = pts_[pi][0] - pos[0]
                dy = pts_[pi][1] - pos[1]
                dz = pts_[pi][2] - pos[2]
                zc = rot[2][0] * dx + rot[2][1] * dy + rot[2][2] * dz
                if zc <= _EPS:
                    e = 1000.0
                else:
                    xc = rot[0][0] * dx + rot[0][1] * dy + rot[0][2] * dz
                    yc = rot[1][0] * dx + rot[1][1] * dy + rot[1][2] * dz
                    xd, yd = _distort_normalized(xc / zc, yc / zc, k_)
                    e = math.hypot(k_.cx + k_.fx * xd - uv[0],
                                   k_.cy + k_.fy * yd - uv[1])
                sq += e * e
                huber = e * e if e <= robust_px else \
                    2 * robust_px * e - robust_px ** 2
                total += track_w[pi] * huber
        if baseline0:
            d = _norm(_sub(poses_[1].position, poses_[0].position))
            total += (300.0 * (d - baseline0)) ** 2
        if intr_names and prior_weight:
            for name, off in zip(intr_names, intrinsics_offsets(k_)):
                total += (prior_weight * off / prior_sigmas[name]) ** 2
        return total, (math.sqrt(sq / count) if count else math.inf), count

    cur_cost, rmse_before, n_obs = cost_and_rmse(poses, pts, k)
    lam, run = 1e-3, 0
    for run in range(1, iterations + 1):
        # ---- assemble normal equations
        hcc = [[0.0] * n_red for _ in range(n_red)]
        gc = [0.0] * n_red
        # per point: [Hpp 3x3, gp 3, {reduced_idx: Hcp row (3,)}]
        point_blocks = [[[[0.0] * 3 for _ in range(3)], [0.0] * 3, {}]
                        for _ in pts]
        for ci, pose in enumerate(poses):
            off = offsets[ci]
            for pi, uv in enumerate(obs[ci]):
                if uv is None or track_w[pi] == 0:
                    continue
                proj, j_cam, j_pt, j_intr = _projection_jacobian(
                    pose, pts[pi], k)
                if proj is None:
                    continue
                res = (proj[0] - uv[0], proj[1] - uv[1])
                e = math.hypot(*res)
                w = track_w[pi] * (1.0 if e <= robust_px or e < _EPS
                                   else robust_px / e)
                idxs, j_rows = [], [[], []]
                if off >= 0:
                    idxs += list(range(off, off + cam_block))
                    for i in range(2):
                        j_rows[i] += list(j_cam[i][:cam_block])
                for j, name in enumerate(intr_names):
                    idxs.append(intr_offset + j)
                    if name == "log_f":
                        col = (j_intr["log_fx"][0], j_intr["log_fy"][1])
                    else:
                        col = j_intr[name]
                    j_rows[0].append(col[0])
                    j_rows[1].append(col[1])
                hpp, gp, hcp = point_blocks[pi]
                for a in range(3):
                    gp[a] += w * (j_pt[0][a] * res[0] + j_pt[1][a] * res[1])
                    for b in range(3):
                        hpp[a][b] += w * (j_pt[0][a] * j_pt[0][b]
                                          + j_pt[1][a] * j_pt[1][b])
                for a, ia in enumerate(idxs):
                    gc[ia] += w * (j_rows[0][a] * res[0]
                                   + j_rows[1][a] * res[1])
                    row = hcc[ia]
                    ja0, ja1 = j_rows[0][a], j_rows[1][a]
                    for b, ib in enumerate(idxs):
                        row[ib] += w * (ja0 * j_rows[0][b]
                                        + ja1 * j_rows[1][b])
                    cross = hcp.setdefault(ia, [0.0, 0.0, 0.0])
                    for b in range(3):
                        cross[b] += w * (ja0 * j_pt[0][b]
                                         + ja1 * j_pt[1][b])
        if baseline0 and not fix_positions:
            # residual 300*(|C1-C0|-d0); dC/ddt = -R^T, dC/ddw = 0
            delta_c = _sub(poses[1].position, poses[0].position)
            dist = _norm(delta_c)
            if dist > _EPS:
                unit = _scale(delta_c, 1.0 / dist)
                res_s = 300.0 * (dist - baseline0)
                grads = {}
                if offsets[1] >= 0:
                    g1 = _scale(_mat_vec(poses[1].rotation, unit), -300.0)
                    for a in range(3):
                        grads[offsets[1] + 3 + a] = g1[a]
                if offsets[0] >= 0:
                    g0 = _scale(_mat_vec(poses[0].rotation, unit), 300.0)
                    for a in range(3):
                        grads[offsets[0] + 3 + a] = g0[a]
                for ia, ga in grads.items():
                    gc[ia] += ga * res_s
                    for ib, gb in grads.items():
                        hcc[ia][ib] += ga * gb

        if intr_names and prior_weight:
            for j, (name, off) in enumerate(
                    zip(intr_names, intrinsics_offsets(k))):
                ia = intr_offset + j
                grad = prior_weight / prior_sigmas[name]
                gc[ia] += grad * grad * off
                hcc[ia][ia] += grad * grad

        def solve_damped(lam_):
            # Schur-eliminate points, solve reduced camera system
            s_mat = [row[:] for row in hcc]
            rhs = [-g for g in gc]
            for i in range(n_red):
                s_mat[i][i] += lam_ * max(hcc[i][i], 1e-12)
            inv_blocks = []
            for hpp, gp, hcp in point_blocks:
                if not hcp:
                    inv_blocks.append(None)
                    continue
                damped = [[hpp[a][b] + (lam_ * max(hpp[a][a], 1e-12)
                                         if a == b else 0.0)
                           for b in range(3)] for a in range(3)]
                try:
                    inv = _inv3(tuple(tuple(r) for r in damped))
                except ValueError:
                    inv_blocks.append(None)
                    continue
                inv_blocks.append(inv)
                # rhs += Hcp Hpp^-1 gp ; S -= Hcp Hpp^-1 Hpc
                tmp_gp = _mat_vec(inv, tuple(gp))
                items = list(hcp.items())
                for ia, row_a in items:
                    rhs[ia] += (row_a[0] * tmp_gp[0] + row_a[1] * tmp_gp[1]
                                + row_a[2] * tmp_gp[2])
                    # w_a = Hpp^-1 row_a (symmetric)
                    w0 = inv[0][0] * row_a[0] + inv[0][1] * row_a[1] \
                        + inv[0][2] * row_a[2]
                    w1 = inv[1][0] * row_a[0] + inv[1][1] * row_a[1] \
                        + inv[1][2] * row_a[2]
                    w2 = inv[2][0] * row_a[0] + inv[2][1] * row_a[1] \
                        + inv[2][2] * row_a[2]
                    s_row = s_mat[ia]
                    for ib, row_b in items:
                        s_row[ib] -= w0 * row_b[0] + w1 * row_b[1] \
                            + w2 * row_b[2]
            try:
                delta_red = _solve_spd(s_mat, rhs)
            except ValueError:
                delta_red = _solve_linear(s_mat, rhs)
            delta_pts = []
            for (hpp, gp, hcp), inv in zip(point_blocks, inv_blocks):
                if inv is None:
                    delta_pts.append((0.0, 0.0, 0.0))
                    continue
                acc = list(gp)
                for ia, row_a in hcp.items():
                    d = delta_red[ia]
                    for a in range(3):
                        acc[a] += row_a[a] * d
                delta_pts.append(_scale(_mat_vec(inv, tuple(acc)), -1.0))
            return delta_red, delta_pts

        improved = False
        for _ in range(25):
            try:
                delta_red, delta_pts = solve_damped(lam)
            except ValueError:
                lam *= 10
                continue
            trial_poses = []
            for ci, pose in enumerate(poses):
                off = offsets[ci]
                if off < 0:
                    trial_poses.append(CameraPose(pose.position,
                                                  pose.rotation, k))
                    continue
                dw = tuple(delta_red[off:off + 3])
                rot = _mat_mul(_rodrigues(dw), pose.rotation)
                if fix_positions:
                    pos = pose.position
                else:
                    dt = tuple(delta_red[off + 3:off + 6])
                    t_new = _add(_mat_vec(_rodrigues(dw), pose.t), dt)
                    pos = _scale(_mat_vec(_transpose(rot), t_new), -1.0)
                trial_poses.append(CameraPose(pos, rot, k))
            trial_k = _apply_intrinsics_delta(
                k, intr_names,
                delta_red[intr_offset:intr_offset + len(intr_names)]) \
                if intr_names else k
            trial_poses = [CameraPose(p.position, p.rotation, trial_k)
                           for p in trial_poses]
            trial_pts = [_add(p, d) for p, d in zip(pts, delta_pts)]
            trial_cost, _, _ = cost_and_rmse(trial_poses, trial_pts,
                                             trial_k)
            if trial_cost < cur_cost:
                rel = (cur_cost - trial_cost) / max(1.0, cur_cost)
                poses, pts, k, cur_cost = (trial_poses, trial_pts,
                                           trial_k, trial_cost)
                lam = max(lam / 3, 1e-12)
                improved = True
                if rel < 1e-9 or cur_cost < 1e-18:
                    run = run  # converged; outer loop will exit below
                    improved = "converged"
                break
            lam *= 10
            if lam > 1e13:
                break
        if not improved or improved == "converged":
            break
    _, rmse_after, _ = cost_and_rmse(poses, pts, k)
    return BundleResult(poses, pts, k, rmse_before, rmse_after, run, n_obs)


def track_errors(cameras, points, observations, intrinsics=None):
    """Per-track reprojection stats: [{rmse_px, max_px, views}, ...].
    Blender's error cleanup filters on exactly these numbers."""
    poses = [c.pose if isinstance(c, CameraSolve) else c for c in cameras]
    k = intrinsics or next((p.intrinsics for p in poses
                            if p is not None and p.intrinsics), None)
    if k is None:
        raise ValueError("track_errors needs intrinsics")
    out = []
    for pi, point in enumerate(points):
        errs = []
        if point is not None:
            for ci, pose in enumerate(poses):
                uv = observations[ci][pi]
                if uv is not None and pose is not None:
                    errs.append(reprojection_errors([point], [uv], pose,
                                                    k)[0])
        finite = [e for e in errs if math.isfinite(e)]
        out.append({"rmse_px": _rmse(finite) if finite else math.inf,
                    "max_px": max(finite) if finite else math.inf,
                    "views": len(errs)})
    return out


# -------------------------------------- incremental reconstruction (SfM)
def _track_observations(tracks):
    """Normalize track input to (observations[frame][track], names).
    Accepts {name: positions}, [MarkerTrack], or track-major
    [[(x, y)|None per frame], ...]."""
    if isinstance(tracks, dict):
        names = list(tracks)
        columns = [list(tracks[name]) for name in names]
    else:
        columns, names = [], []
        for i, track in enumerate(tracks):
            if isinstance(track, MarkerTrack):
                names.append(track.name)
                columns.append(track.positions)
            else:
                names.append(f"track_{i}")
                columns.append(list(track))
    if not columns:
        raise ValueError("no tracks given")
    n_frames = max(len(c) for c in columns)
    observations = [[(_vec(c[f], 2, "track point")
                       if f < len(c) and c[f] is not None else None)
                      for c in columns] for f in range(n_frames)]
    return observations, names


@dataclass
class Reconstruction:
    """Solved matchmove: cameras per frame (None = could not register),
    3D points per track (None = not triangulated / dropped as outlier),
    shared intrinsics.  Up to similarity until scaled/oriented."""
    cameras: list
    points: list
    intrinsics: Intrinsics
    observations: list = field(default_factory=list)
    keyframes: tuple = ()
    dropped: list = field(default_factory=list)
    track_names: list = field(default_factory=list)
    rmse_px: float = math.inf

    @property
    def registered_frames(self):
        return [i for i, c in enumerate(self.cameras) if c is not None]

    @property
    def reconstructed_points(self):
        return [i for i, p in enumerate(self.points) if p is not None]

    def point_errors(self):
        return track_errors(self.cameras, self.points, self.observations,
                            self.intrinsics)

    def summary(self):
        return {"frames": len(self.cameras),
                "registered": len(self.registered_frames),
                "tracks": len(self.points),
                "points": len(self.reconstructed_points),
                "dropped": len(self.dropped),
                "keyframes": list(self.keyframes),
                "rmse_px": round(self.rmse_px, 4),
                "fx": round(self.intrinsics.fx, 2),
                "fy": round(self.intrinsics.fy, 2),
                "k1": round(self.intrinsics.k1, 5)}


def _overall_rmse(cameras, points, observations, intrinsics):
    sq, count = 0.0, 0
    for ci, pose in enumerate(cameras):
        if pose is None:
            continue
        for pi, uv in enumerate(observations[ci]):
            if uv is not None and points[pi] is not None:
                err = reprojection_errors([points[pi]], [uv], pose,
                                          intrinsics)[0]
                if math.isfinite(err):
                    sq += err * err
                    count += 1
    return math.sqrt(sq / count) if count else math.inf


def select_keyframes(tracks, count=2):
    """Greedy keyframe choice: most-observed frame first, then frames
    maximising common tracks x median bearing change (parallax proxy)
    against those already chosen.  Returns sorted frame indices."""
    observations, _ = _track_observations(tracks)
    n_frames = len(observations)
    if count < 1 or count > n_frames:
        raise ValueError("count must be within the frame range")
    counts = [sum(uv is not None for uv in row) for row in observations]
    chosen = [max(range(n_frames), key=lambda f: counts[f])]

    def pair_score(a, b):
        common = [(observations[a][i], observations[b][i])
                  for i in range(len(observations[a]))
                  if observations[a][i] and observations[b][i]]
        if len(common) < 8:
            return 0.0
        moves = sorted(math.dist(u, v) for u, v in common)
        return len(common) * min(moves[len(moves) // 2], 200.0)

    while len(chosen) < count:
        best = max((f for f in range(n_frames) if f not in chosen),
                   key=lambda f: min(pair_score(f, c) for c in chosen))
        chosen.append(best)
    return tuple(sorted(chosen))


def reconstruct(tracks, intrinsics, *, keyframes=None, refine_focal=False,
                refine_principal=False, refine_distortion=False,
                weights=None, ransac_threshold_px=1.5, max_rmse_px=None,
                min_parallax_deg=1.0, bundle_iterations=25, seed=1):
    """Matchmove solve from 2D tracks alone -- no known 3D points.

    ``tracks`` is {name: [(x, y)|None per frame]}, [MarkerTrack] (e.g.
    from auto_track), or track-major lists.  Bootstraps from the best
    two-view pair (essential matrix + cheirality), registers remaining
    frames by PnP, triangulates, and bundle-adjusts (sparse LM; focal /
    principal point / distortion refined jointly when asked).

    Gauge: first keyframe at the origin looking along +Y (Z-up if that
    camera was level), bootstrap baseline = 1.  Pin real scale and floor
    with set_scale()/orient_reconstruction().  Frames that cannot be
    registered stay None in the result -- never silently invented.
    ``max_rmse_px`` drops tracks whose final reprojection RMSE exceeds
    it (Blender error cleanup) and re-adjusts once."""
    observations, names = _track_observations(tracks)
    n_frames, n_tracks = len(observations), len(names)
    if n_frames < 2 or n_tracks < 8:
        raise ValueError("reconstruct needs >= 2 frames and >= 8 tracks")
    k = intrinsics
    track_w = [1.0] * n_tracks if weights is None else list(weights)

    def common(a, b):
        return [i for i in range(n_tracks)
                if observations[a][i] and observations[b][i]]

    # ---- choose bootstrap pair
    if keyframes is not None:
        pair = tuple(keyframes)
        if len(pair) != 2 or pair[0] == pair[1]:
            raise ValueError("keyframes must be two different frames")
        candidates = [pair]
    else:
        scored = []
        for a in range(n_frames):
            for b in range(a + 1, n_frames):
                n_common = len(common(a, b))
                if n_common >= 12:
                    scored.append((n_common * math.sqrt(b - a), a, b))
        scored.sort(reverse=True)
        candidates = [(a, b) for _, a, b in scored[:6]]
        if not candidates:
            raise ValueError("no frame pair shares >= 12 tracks -- "
                             "tracks are too short to bootstrap")
    best = None
    for a, b in candidates:
        idx = common(a, b)
        try:
            rel = recover_relative_pose(
                [observations[a][i] for i in idx],
                [observations[b][i] for i in idx], k,
                ransac_threshold_px=ransac_threshold_px,
                ransac_iterations=250, seed=seed)
        except ValueError:
            continue
        score = (len(rel.inliers) * min(rel.parallax_deg, 15.0)
                 * rel.cheirality / (1.0 + rel.rmse_px))
        if best is None or score > best[0]:
            best = (score, a, b, idx, rel)
    if best is None:
        raise ValueError("two-view bootstrap failed for every candidate "
                         "pair (pure rotation? planar scene? bad tracks?)")
    _, frame_a, frame_b, idx, rel = best
    if rel.parallax_deg < min_parallax_deg:
        raise ValueError(f"bootstrap parallax {rel.parallax_deg:.2f} deg "
                         f"< {min_parallax_deg} -- camera barely translates; "
                         "use solve_tripod for rotation-only shots")

    # ---- gauge: keyframe A at origin, looking +Y, Z up if it was level
    rot_a = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))
    cameras = [None] * n_frames
    cameras[frame_a] = CameraPose((0.0, 0.0, 0.0), rot_a, k)
    cameras[frame_b] = rel.second_pose(cameras[frame_a], 1.0, k)
    points = [None] * n_tracks
    inlier_tracks = {idx[i] for i in rel.inliers}

    def triangulate_track(pi):
        views = [(cameras[f], k, observations[f][pi])
                 for f in range(n_frames)
                 if cameras[f] is not None and observations[f][pi]]
        if len(views) < 2:
            return None
        try:
            point, rmse = triangulate(views)
        except ValueError:
            return None
        if rmse > 5.0:
            return None
        for pose, _, _ in views:      # must be in front of every view
            if pose.to_camera(point)[2] <= 0:
                return None
        return point

    for pi in inlier_tracks:
        points[pi] = triangulate_track(pi)
    if sum(p is not None for p in points) < 8:
        raise ValueError("bootstrap triangulated < 8 points")

    def bundle(refine_intrinsics):
        nonlocal k
        registered = [frame_a, frame_b] + [
            f for f in range(n_frames)
            if cameras[f] is not None and f not in (frame_a, frame_b)]
        known = [i for i, p in enumerate(points) if p is not None]
        if len(known) < 8:
            return
        sub_obs = [[observations[f][i] for i in known]
                   for f in registered]
        # Refining intrinsics from the 2-view bootstrap alone is too
        # ill-conditioned; start once >=4 cameras are registered so the
        # geometry does not warp itself around a wrong focal length.
        use_refine = refine_intrinsics or len(registered) >= 4
        result = bundle_adjust_sparse(
            [cameras[f] for f in registered], [points[i] for i in known],
            sub_obs, k,
            refine_focal=refine_focal if use_refine else False,
            refine_principal=refine_principal if use_refine else False,
            refine_distortion=refine_distortion if use_refine else False,
            weights=[track_w[i] for i in known],
            iterations=bundle_iterations if refine_intrinsics else 8,
            fix_first_camera=True, fix_scale=True)
        k = result.intrinsics
        for f, pose in zip(registered, result.cameras):
            cameras[f] = pose
        for i, point in zip(known, result.points):
            points[i] = point

    bundle(False)
    # ---- incremental registration
    tried = set()
    while True:
        best_frame, best_known = None, []
        for f in range(n_frames):
            if cameras[f] is not None or f in tried:
                continue
            known = [i for i in range(n_tracks)
                     if points[i] is not None and observations[f][i]]
            if len(known) > len(best_known):
                best_frame, best_known = f, known
        if best_frame is None or len(best_known) < 8:
            break
        tried.add(best_frame)
        try:
            solve = solve_camera(
                [points[i] for i in best_known],
                [observations[best_frame][i] for i in best_known], k,
                ransac=True, ransac_threshold_px=3.0,
                ransac_iterations=150, seed=seed)
        except ValueError:
            continue
        if len(solve.inliers) < max(8, 0.4 * len(best_known)):
            continue
        cameras[best_frame] = CameraPose(solve.position, solve.rotation, k)
        for pi in range(n_tracks):
            if points[pi] is None:
                points[pi] = triangulate_track(pi)
        bundle(False)
    # final adjustment with intrinsics refinement, then error cleanup
    bundle(True)
    dropped = []
    errors = track_errors(cameras, points, observations, k)
    for pi in range(n_tracks):
        if points[pi] is not None and (
                not math.isfinite(errors[pi]["rmse_px"])
                or (max_rmse_px is not None
                    and errors[pi]["rmse_px"] > max_rmse_px)):
            points[pi] = None
            dropped.append(pi)
    if dropped:
        bundle(True)
    cameras = [CameraPose(c.position, c.rotation, k) if c else None
               for c in cameras]
    return Reconstruction(
        cameras, points, k, observations, (frame_a, frame_b), dropped,
        names, _overall_rmse(cameras, points, observations, k))


def apply_similarity(cameras, points, scale, rotation, translation):
    """Apply X' = scale*R*X + t to cameras and points (None preserved)."""
    out_cameras = []
    for pose in cameras:
        if pose is None:
            out_cameras.append(None)
            continue
        pos = _add(_scale(_mat_vec(rotation, pose.position), scale),
                   translation)
        rot = _mat_mul(pose.rotation, _transpose(rotation))
        out_cameras.append(CameraPose(pos, rot, pose.intrinsics))
    out_points = [None if p is None else
                  _add(_scale(_mat_vec(rotation, p), scale), translation)
                  for p in points]
    return out_cameras, out_points


def _resolve_point(recon, ref):
    if isinstance(ref, int):
        point = recon.points[ref]
        if point is None:
            raise ValueError(f"track {ref} has no reconstructed point")
        return point
    return _vec(ref, 3, "point")


def set_scale(recon, point_a, point_b, distance):
    """Blender Set Scale: rescale the reconstruction so the distance
    between two reconstructed points (indices or xyz) is ``distance``
    metres.  Returns a new Reconstruction."""
    distance = _finite(distance, "distance")
    if distance <= 0:
        raise ValueError("distance must be positive")
    a = _resolve_point(recon, point_a)
    b = _resolve_point(recon, point_b)
    current = _norm(_sub(b, a))
    if current < _EPS:
        raise ValueError("scale points coincide")
    factor = distance / current
    cameras, points = apply_similarity(
        recon.cameras, recon.points, factor,
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (0.0, 0.0, 0.0))
    return Reconstruction(cameras, points, recon.intrinsics,
                          recon.observations, recon.keyframes,
                          recon.dropped, recon.track_names, recon.rmse_px)


def orient_reconstruction(recon, origin, *, x_axis=None, floor_points=None,
                          z_axis=None):
    """Blender Set Origin / Set Axis / Set Floor in one call.

    ``origin`` (track index or xyz) becomes (0,0,height above floor);
    the floor plane through ``floor_points`` (indices/xyz, >=3) becomes
    z=0 with +Z
    toward the cameras (or ``z_axis`` point defines +Z directly);
    ``x_axis`` point defines +X within the floor plane."""
    origin_pt = _resolve_point(recon, origin)
    floor_centroid = None
    if floor_points is not None:
        floor = [_resolve_point(recon, p) for p in floor_points]
        floor_centroid, normal, _ = fit_plane(floor)
        cam_positions = [c.position for c in recon.cameras if c]
        if cam_positions:
            mean_cam = tuple(sum(c[i] for c in cam_positions)
                             / len(cam_positions) for i in range(3))
            if _dot(normal, _sub(mean_cam, origin_pt)) < 0:
                normal = _scale(normal, -1.0)
        z_dir = normal
    elif z_axis is not None:
        z_dir = _unit(_sub(_resolve_point(recon, z_axis), origin_pt),
                      "z_axis")
    else:
        raise ValueError("orient_reconstruction needs floor_points or "
                         "z_axis")
    if x_axis is not None:
        x_raw = _sub(_resolve_point(recon, x_axis), origin_pt)
        x_dir = _unit(_sub(x_raw, _scale(z_dir, _dot(x_raw, z_dir))),
                      "x_axis (parallel to floor normal?)")
    else:
        helper = (1.0, 0.0, 0.0) if abs(z_dir[0]) < 0.9 else (0.0, 1.0, 0.0)
        x_dir = _unit(_sub(helper, _scale(z_dir, _dot(helper, z_dir))))
    y_dir = _cross(z_dir, x_dir)
    basis = (x_dir, y_dir, z_dir)          # rows: world -> oriented
    # Origin lands at (0, 0, z0): x/y zero always; z0 is its height
    # above the floor plane (0 when no floor plane was given, or the
    # origin point lies on the floor).
    z0 = _dot(z_dir, _sub(origin_pt, floor_centroid)) \
        if floor_centroid is not None else 0.0
    translation = _sub((0.0, 0.0, z0), _mat_vec(basis, origin_pt))
    cameras, points = apply_similarity(
        recon.cameras, recon.points, 1.0, basis, translation)
    return Reconstruction(cameras, points, recon.intrinsics,
                          recon.observations, recon.keyframes,
                          recon.dropped, recon.track_names, recon.rmse_px)


# ------------------------------------------------------------- tripod solve
def _lm_numeric(params, residual_fn, iterations=40, robust_px=4.0,
                paired=True):
    """Small dense LM with numeric Jacobian (tripod refinement steps)."""
    params = list(params)
    res = residual_fn(params)

    def cost(r):
        total = 0.0
        if paired:
            for i in range(0, len(r), 2):
                e = math.hypot(r[i], r[i + 1])
                total += e * e if e <= robust_px else \
                    2 * robust_px * e - robust_px ** 2
        else:
            for e in r:
                e = abs(e)
                total += e * e if e <= robust_px else \
                    2 * robust_px * e - robust_px ** 2
        return total

    cur, lam = cost(res), 1e-3
    for _ in range(iterations):
        jac = []
        for j in range(len(params)):
            step = 1e-6 * max(1.0, abs(params[j]))
            trial = list(params)
            trial[j] += step
            r2 = residual_fn(trial)
            jac.append([(r2[i] - res[i]) / step for i in range(len(res))])
        weights = []
        if paired:
            for i in range(0, len(res), 2):
                e = math.hypot(res[i], res[i + 1])
                w = 1.0 if e <= robust_px or e < _EPS \
                    else math.sqrt(robust_px / e)
                weights += [w, w]
        else:
            for e in res:
                e = abs(e)
                weights.append(1.0 if e <= robust_px or e < _EPS
                               else math.sqrt(robust_px / e))
        n = len(params)
        ata = [[sum(weights[i] ** 2 * jac[a][i] * jac[b][i]
                    for i in range(len(res))) for b in range(n)]
               for a in range(n)]
        atb = [-sum(weights[i] ** 2 * jac[a][i] * res[i]
                    for i in range(len(res))) for a in range(n)]
        improved = False
        for _ in range(25):
            damped = [[ata[a][b] + (lam * max(ata[a][a], 1e-12)
                                     if a == b else 0.0)
                       for b in range(n)] for a in range(n)]
            try:
                delta = _solve_linear(damped, atb)
            except ValueError:
                lam *= 10
                continue
            trial = [params[i] + delta[i] for i in range(n)]
            trial_res = residual_fn(trial)
            if cost(trial_res) < cur:
                params, res, cur = trial, trial_res, cost(trial_res)
                lam = max(lam / 3, 1e-12)
                improved = True
                break
            lam *= 10
            if lam > 1e12:
                break
        if not improved:
            break
    return params


@dataclass
class TripodSolve:
    """Rotation-only solve: one world->camera rotation per frame (None =
    could not register), shared intrinsics, track directions in the
    reference camera's frame."""
    rotations: list
    intrinsics: Intrinsics
    directions: list = field(default_factory=list)
    reference_frame: int = 0
    rmse_px: float = math.inf

    def poses(self, position=(0.0, 0.0, 0.0)):
        return [None if r is None else
                CameraPose(_vec(position, 3, "position"), r,
                           self.intrinsics) for r in self.rotations]

    def summary(self):
        return {"frames": len(self.rotations),
                "registered": sum(r is not None for r in self.rotations),
                "reference_frame": self.reference_frame,
                "rmse_px": round(self.rmse_px, 4),
                "fx": round(self.intrinsics.fx, 2),
                "k1": round(self.intrinsics.k1, 5)}


def solve_tripod(tracks, intrinsics, *, reference_frame=0,
                 refine_focal=False, refine_distortion=False,
                 iterations=6):
    """Blender Tripod solve: camera rotates in place (pan/tilt/roll),
    no translation -- essential-matrix SfM is degenerate here, this is
    the right tool.  Alternates track-direction averaging and per-frame
    rotation LM, then jointly refines rotations + shared focal/distortion
    with directions eliminated (variable projection).  Focal recovery
    from pure rotation is weakly identifiable -- expect it to move
    toward truth, not land exactly, unless rotations are large."""
    observations, names = _track_observations(tracks)
    n_frames, n_tracks = len(observations), len(names)
    if not 0 <= reference_frame < n_frames:
        raise ValueError("reference_frame out of range")
    k = intrinsics
    identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    rotations = [None] * n_frames
    rotations[reference_frame] = identity
    directions = [None] * n_tracks

    def bearing(uv, k_=None):
        return _unit(_bearings([uv], k_ or k)[0])

    for pi in range(n_tracks):
        if observations[reference_frame][pi]:
            directions[pi] = bearing(observations[reference_frame][pi])
    # register frames greedily as directions become known
    progress = True
    while progress:
        progress = False
        for f in range(n_frames):
            if rotations[f] is not None:
                continue
            common = [pi for pi in range(n_tracks)
                      if directions[pi] and observations[f][pi]]
            if len(common) < 3:
                continue
            rotations[f] = _kabsch_rotation(
                [directions[pi] for pi in common],
                [bearing(observations[f][pi]) for pi in common])
            progress = True
        for pi in range(n_tracks):
            if directions[pi] is None:
                for f in range(n_frames):
                    if rotations[f] and observations[f][pi]:
                        directions[pi] = _unit(_mat_vec(
                            _transpose(rotations[f]),
                            bearing(observations[f][pi])))
                        progress = True
                        break
    if sum(r is not None for r in rotations) < 2:
        raise ValueError("tripod solve registered < 2 frames -- tracks "
                         "do not overlap the reference frame")

    def project_direction(rotation, direction, k_):
        d = _mat_vec(rotation, direction)
        if d[2] <= _EPS:
            return None
        xd, yd = _distort_normalized(d[0] / d[2], d[1] / d[2], k_)
        return (k_.cx + k_.fx * xd, k_.cy + k_.fy * yd)

    for _ in range(min(iterations, 3)):
        # directions: mean of back-rotated bearings
        for pi in range(n_tracks):
            acc = [0.0, 0.0, 0.0]
            seen = 0
            for f in range(n_frames):
                if rotations[f] and observations[f][pi]:
                    b = _mat_vec(_transpose(rotations[f]),
                                 bearing(observations[f][pi]))
                    for i in range(3):
                        acc[i] += b[i]
                    seen += 1
            if seen and _norm(acc) > _EPS:
                directions[pi] = _unit(tuple(acc))
        # rotations: per-frame LM (reference fixed as gauge)
        for f in range(n_frames):
            if rotations[f] is None or f == reference_frame:
                continue
            common = [pi for pi in range(n_tracks)
                      if directions[pi] and observations[f][pi]]
            if len(common) < 3:
                continue
            base = rotations[f]

            def residuals(params, common=common, base=base, f=f):
                rot = _mat_mul(_rodrigues(tuple(params)), base)
                out = []
                for pi in common:
                    uv = project_direction(rot, directions[pi], k)
                    obs = observations[f][pi]
                    out += [1e4, 1e4] if uv is None else \
                        [uv[0] - obs[0], uv[1] - obs[1]]
                return out

            delta = _lm_numeric([0.0, 0.0, 0.0], residuals, iterations=25)
            rotations[f] = _mat_mul(_rodrigues(tuple(delta)), base)
    # Joint refinement (variable projection): rotations + shared
    # focal/distortion together, track directions eliminated by
    # recomputing them as the mean back-rotated bearing at every
    # evaluation.  Alternating alone lets free directions absorb a
    # wrong focal length; the joint form is what recovers it.
    intr_names = _intrinsics_param_names(
        "single" if refine_focal else False, False, refine_distortion)
    free_frames = [f for f in range(n_frames)
                   if rotations[f] is not None and f != reference_frame]
    base_rotations = list(rotations)
    obs_list = [(f, pi, observations[f][pi])
                for f in range(n_frames) if rotations[f] is not None
                for pi in range(n_tracks) if observations[f][pi]]

    def joint_residuals(params):
        trial_rot = list(base_rotations)
        for j, f in enumerate(free_frames):
            trial_rot[f] = _mat_mul(
                _rodrigues(tuple(params[3 * j:3 * j + 3])),
                base_rotations[f])
        k_trial = _apply_intrinsics_delta(
            k, intr_names, params[3 * len(free_frames):]) \
            if intr_names else k
        acc = [[0.0, 0.0, 0.0] for _ in range(n_tracks)]
        seen = [0] * n_tracks
        bearings = {}
        for f, pi, uv in obs_list:
            b = bearing(uv, k_trial)
            bearings[(f, pi)] = b
            back = _mat_vec(_transpose(trial_rot[f]), b)
            for i in range(3):
                acc[pi][i] += back[i]
            seen[pi] += 1
        trial_dir = [_unit(tuple(acc[pi])) if seen[pi]
                     and _norm(acc[pi]) > _EPS else None
                     for pi in range(n_tracks)]
        out = []
        for f, pi, uv in obs_list:
            if trial_dir[pi] is None:
                out += [1e4, 1e4]
                continue
            proj = project_direction(trial_rot[f], trial_dir[pi],
                                     k_trial)
            out += [1e4, 1e4] if proj is None else \
                [proj[0] - uv[0], proj[1] - uv[1]]
        return out

    n_params = 3 * len(free_frames) + len(intr_names)
    if n_params:
        delta = _lm_numeric([0.0] * n_params, joint_residuals,
                            iterations=40)
        for j, f in enumerate(free_frames):
            rotations[f] = _mat_mul(
                _rodrigues(tuple(delta[3 * j:3 * j + 3])),
                base_rotations[f])
        if intr_names:
            k = _apply_intrinsics_delta(
                k, intr_names, delta[3 * len(free_frames):])
        for pi in range(n_tracks):
            acc = [0.0, 0.0, 0.0]
            seen = 0
            for f in range(n_frames):
                if rotations[f] and observations[f][pi]:
                    back = _mat_vec(_transpose(rotations[f]),
                                    bearing(observations[f][pi]))
                    for i in range(3):
                        acc[i] += back[i]
                    seen += 1
            if seen and _norm(acc) > _EPS:
                directions[pi] = _unit(tuple(acc))
    sq, count = 0.0, 0
    for f in range(n_frames):
        if rotations[f] is None:
            continue
        for pi in range(n_tracks):
            if directions[pi] and observations[f][pi]:
                uv = project_direction(rotations[f], directions[pi], k)
                if uv:
                    sq += math.dist(uv, observations[f][pi]) ** 2
                    count += 1
    return TripodSolve(rotations, k, directions, reference_frame,
                       math.sqrt(sq / count) if count else math.inf)


# ------------------------------------------------------------- object solve
@dataclass
class ObjectPose:
    """Rigid object in world: point_world = rotation @ point_object +
    position, for one frame."""
    position: tuple
    rotation: tuple               # object -> world
    rmse_px: float
    inliers: list = field(default_factory=list)
    frame: int = 0

    def transform_point(self, point):
        return _add(_mat_vec(self.rotation, _vec(point, 3, "point")),
                    self.position)

    def summary(self):
        return {"frame": self.frame,
                "position": [round(v, 4) for v in self.position],
                "rmse_px": round(self.rmse_px, 4),
                "inliers": len(self.inliers)}


def solve_object(object_points, tracks2d, camera_poses, intrinsics=None,
                 *, ransac=False, **kwargs):
    """Blender Object solve: a rigid object with known 3D marker points
    moves in front of known camera(s).  ``tracks2d[frame]`` aligns with
    ``object_points`` (None = marker hidden); ``camera_poses`` is one
    CameraPose (static camera) or one per frame.  Returns [ObjectPose|
    None] per frame."""
    pts = [_vec(p, 3, "object_point") for p in object_points]
    single = isinstance(camera_poses, (CameraPose, CameraSolve))
    out = []
    for f, frame_uv in enumerate(tracks2d):
        cam = camera_poses if single else camera_poses[f]
        if isinstance(cam, CameraSolve):
            cam = cam.pose
        k = intrinsics or cam.intrinsics
        idx = [i for i, uv in enumerate(frame_uv) if uv is not None]
        if cam is None or len(idx) < 4:
            out.append(None)
            continue
        try:
            solve = solve_camera([pts[i] for i in idx],
                                 [frame_uv[i] for i in idx], k,
                                 ransac=ransac, **kwargs)
        except ValueError:
            out.append(None)
            continue
        # solve.pose: camera in object frame (R_co, centre C_o)
        r_wo = _mat_mul(_transpose(cam.rotation), solve.rotation)
        t_o = _sub(cam.position, _mat_vec(r_wo, solve.position))
        out.append(ObjectPose(t_o, r_wo, solve.rmse_px,
                              [idx[i] for i in solve.inliers], f))
    return out


# ------------------------------------------------------- export / keyframes
def solved_camera_keyframes(recon, fps=24.0):
    """Solved camera as plain keyframe dicts (frame, time, position,
    quaternion wxyz of world->camera, forward, fov) -- feed animation
    tracks, a renderer, or JSON.  Unregistered frames are skipped but
    keep their frame numbers."""
    out = []
    for f, pose in enumerate(recon.cameras):
        if pose is None:
            continue
        out.append({"frame": f, "time": f / fps,
                    "position": pose.position,
                    "quaternion": pose.quaternion,
                    "forward": pose.forward,
                    "fov_degrees": recon.intrinsics.fov_degrees,
                    "fx": recon.intrinsics.fx})
    return out


def camera_animation_tracks(recon, fps=24.0):
    """Solved camera as animation.Track channels (position + quaternion),
    ready to sample in a shot.  Returns {name: Track}."""
    try:
        from .animation import Track
    except ImportError:
        from animation import Track
    keys = solved_camera_keyframes(recon, fps)
    if not keys:
        raise ValueError("no registered cameras to keyframe")
    return {
        "camera_position": Track(
            "camera_position",
            [(k["time"], k["position"]) for k in keys]),
        "camera_quaternion": Track(
            "camera_quaternion",
            [(k["time"], k["quaternion"]) for k in keys]),
    }


def export_colmap(recon, directory):
    """Write a COLMAP text model (cameras.txt / images.txt /
    points3D.txt) -- the interchange format SfM tools read.  Returns
    {path: ..., counts...}.  Distortion exports as OPENCV model."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    k = recon.intrinsics
    width = k.width or int(round(2 * k.cx))
    height = k.height or int(round(2 * k.cy))
    if k.k1 or k.k2 or k.p1 or k.p2:
        cam_line = (f"1 OPENCV {width} {height} {k.fx} {k.fy} {k.cx} "
                    f"{k.cy} {k.k1} {k.k2} {k.p1} {k.p2}")
    else:
        cam_line = f"1 PINHOLE {width} {height} {k.fx} {k.fy} {k.cx} {k.cy}"
    (directory / "cameras.txt").write_text(
        "# Camera list with one line of data per camera:\n"
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        f"# Number of cameras: 1\n{cam_line}\n")
    point_ids = {pi: n + 1 for n, pi in
                 enumerate(recon.reconstructed_points)}
    image_lines = ["# Image list with two lines of data per image:",
                   "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, "
                   "NAME",
                   "#   POINTS2D[] as (X, Y, POINT3D_ID)"]
    registered = recon.registered_frames
    image_lines.append(f"# Number of images: {len(registered)}")
    tracks_of_point = {pi: [] for pi in point_ids}
    for image_id, f in enumerate(registered, start=1):
        pose = recon.cameras[f]
        qw, qx, qy, qz = pose.quaternion
        tx, ty, tz = pose.t
        image_lines.append(
            f"{image_id} {qw} {qx} {qy} {qz} {tx} {ty} {tz} 1 "
            f"frame_{f:05d}.png")
        entries = []
        for pi, uv in enumerate(recon.observations[f]):
            if uv is None:
                continue
            pid = point_ids.get(pi, -1)
            entries.append(f"{uv[0]} {uv[1]} {pid}")
            if pid > 0:
                tracks_of_point[pi].append((image_id,
                                            len(entries) - 1))
        image_lines.append(" ".join(entries))
    (directory / "images.txt").write_text("\n".join(image_lines) + "\n")
    errors = recon.point_errors()
    point_lines = ["# 3D point list with one line of data per point:",
                   "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]",
                   f"# Number of points: {len(point_ids)}"]
    for pi, pid in point_ids.items():
        x, y, z = recon.points[pi]
        track = " ".join(f"{img} {idx}"
                         for img, idx in tracks_of_point[pi])
        point_lines.append(
            f"{pid} {x} {y} {z} 255 255 255 "
            f"{errors[pi]['rmse_px']:.4f} {track}")
    (directory / "points3D.txt").write_text("\n".join(point_lines) + "\n")
    return {"directory": str(directory), "cameras": 1,
            "images": len(registered), "points": len(point_ids)}


# ------------------------------------------------- depth from solved views
@dataclass
class DepthMap:
    """Plane-sweep depth: depth[row][col] is camera-Z depth in metres
    (None = no confident match), sampled every ``stride`` pixels."""
    depth: list
    confidence: list
    stride: int = 1

    @property
    def valid_fraction(self):
        flat = [d for row in self.depth for d in row]
        return (sum(d is not None for d in flat) / len(flat)
                if flat else 0.0)

    def summary(self):
        vals = sorted(d for row in self.depth for d in row if d)
        return {"rows": len(self.depth),
                "cols": len(self.depth[0]) if self.depth else 0,
                "valid_fraction": round(self.valid_fraction, 3),
                "median_depth": round(vals[len(vals) // 2], 3)
                if vals else None}


def depth_from_views(frame_a, frame_b, pose_a, pose_b, intrinsics, *,
                     depth_range=(0.5, 10.0), steps=48, patch_radius=2,
                     stride=2, min_confidence=0.5):
    """Dense depth by plane sweep between two solved views: each pixel
    of frame A is back-projected at log-spaced depths, projected into
    frame B, and scored by patch NCC.  Needs textured, mostly-static
    scene and the solved poses (e.g. from reconstruct()).  Frames are
    grayscale rows or flat bytes with the intrinsics' width/height."""
    k = intrinsics
    frame_size = (k.width, k.height) if k.width and k.height else None
    grid_a, wa, ha = _to_grid(frame_a, frame_size)
    grid_b, wb, hb = _to_grid(frame_b, frame_size)
    lo, hi = depth_range
    if lo <= 0 or hi <= lo or steps < 2:
        raise ValueError("depth_range must be positive and increasing")
    log_lo, log_hi = math.log(lo), math.log(hi)
    depths = [math.exp(log_lo + (log_hi - log_lo) * i / (steps - 1))
              for i in range(steps)]
    offsets = [(dx, dy) for dy in range(-patch_radius, patch_radius + 1)
               for dx in range(-patch_radius, patch_radius + 1)]
    depth_rows, conf_rows = [], []
    for py in range(0, ha, stride):
        depth_row, conf_row = [], []
        for px in range(0, wa, stride):
            patch_a = [_sample(grid_a, wa, ha,
                               min(max(px + dx, 0), wa - 1),
                               min(max(py + dy, 0), ha - 1))
                       for dx, dy in offsets]
            if max(patch_a) - min(patch_a) < 1e-6:
                depth_row.append(None)
                conf_row.append(0.0)
                continue
            bearing = _bearings([(float(px), float(py))], k)[0]
            # world point = C_a + depth * ray (ray not unit: bearing z=1,
            # so the parameter is camera-Z depth as documented)
            ray = _mat_vec(_transpose(pose_a.rotation), bearing)
            rot_b, pos_b = pose_b.rotation, pose_b.position
            scores = []
            for depth in depths:
                wx = pose_a.position[0] + ray[0] * depth - pos_b[0]
                wy = pose_a.position[1] + ray[1] * depth - pos_b[1]
                wz = pose_a.position[2] + ray[2] * depth - pos_b[2]
                zc = rot_b[2][0] * wx + rot_b[2][1] * wy + rot_b[2][2] * wz
                if zc <= _EPS:
                    scores.append(-2.0)
                    continue
                xc = rot_b[0][0] * wx + rot_b[0][1] * wy + rot_b[0][2] * wz
                yc = rot_b[1][0] * wx + rot_b[1][1] * wy + rot_b[1][2] * wz
                xd, yd = _distort_normalized(xc / zc, yc / zc, k)
                ux, uy = k.cx + k.fx * xd, k.cy + k.fy * yd
                if not (patch_radius <= ux <= wb - 1 - patch_radius
                        and patch_radius <= uy <= hb - 1 - patch_radius):
                    scores.append(-2.0)
                    continue
                cx_i, cy_i = round(ux), round(uy)
                patch_b = [grid_b[cy_i + dy][cx_i + dx]
                           for dx, dy in offsets]
                scores.append(_ncc(patch_a, patch_b))
            best = max(range(steps), key=lambda i: scores[i])
            conf = scores[best]
            if conf < min_confidence:
                depth_row.append(None)
                conf_row.append(round(conf, 4))
                continue
            depth = depths[best]
            if 0 < best < steps - 1:      # parabolic sub-step refine
                y0, y1, y2 = scores[best - 1], scores[best], scores[best + 1]
                denom = y0 - 2 * y1 + y2
                if abs(denom) > _EPS:
                    shift = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
                    depth = math.exp(math.log(depth) + shift
                                     * (log_hi - log_lo) / (steps - 1))
            depth_row.append(depth)
            conf_row.append(round(conf, 4))
        depth_rows.append(depth_row)
        conf_rows.append(conf_row)
    return DepthMap(depth_rows, conf_rows, stride)


def cheat_sheet():
    return """tracking -- marker tracking / camera solve / mocap (Z-up, metres)
  track_markers(frames, {"name": (x, y)})   template-NCC 2D marker tracks
  clean_track(track)                        despike + fill gaps
  detect_features(frame)                    auto Shi-Tomasi corners
  klt_track(prev, next, points)             pyramidal Lucas-Kanade flow
  auto_track(frames)                        detect + KLT through a clip
  estimate_homography/_affine/_similarity(src, dst, ransac=True)
  track_planar(frames, corners4)            plane/screen quad tracking
  stabilize(frames, warp=True)              smoothed-path corrections
  warp_points(matrix, pts) / warp_frame(frame, matrix)
  Intrinsics(fx, fy, cx, cy) / .from_fov(w, h, deg)
  solve_camera(pts3d, pts2d, K, ransac=True) -> pose + rmse_px + inliers
  solve_camera_sequence(pts3d, tracks2d, K)  one camera per frame
  solve_planar_camera(plane_uv, pts2d, K)    floor/wall markers (>=4)
  triangulate([(pose, K, uv), ...])          3D point from >=2 views
  bundle_adjust(cameras, pts3d, obs)         refine cameras + points
  reconstruct(tracks, K, refine_focal=True)  matchmove from 2D tracks
    alone: essential bootstrap + PnP + sparse-LM bundle adjustment;
    gauge baseline=1 until set_scale(rec, i, j, metres)
  orient_reconstruction(rec, origin, x_axis=i, floor_points=[...])
  recover_relative_pose(uv1, uv2, K)         two-view motion, no 3D known
  bundle_adjust_sparse(cams, pts, obs, K, refine_distortion=True)
  solve_tripod(tracks, K)                    rotation-only (pan/tilt) solve
  solve_object(obj_pts, tracks2d, cam)       rigid object motion per frame
  select_keyframes(tracks, 2) / track_errors(cams, pts, obs)
  export_colmap(rec, dir) / solved_camera_keyframes(rec, fps)
  camera_animation_tracks(rec, fps)          animation.Track channels
  depth_from_views(frame_a, frame_b, pose_a, pose_b, K)  plane-sweep depth
  intrinsics_from_focal_mm(24, 36, 1920, 1080)
  load_bvh("walk.bvh")                       mocap FK, Z-up metres
  load_trc / load_marker_csv                 marker mocap
  mocap_to_armature(clip, frame)             skeleton -> rigging.Armature
  retarget_to_armature(clip, arm, mapping)   aim bones at joints
Limits: no SLAM/rolling shutter; stabilization + reconstruction assume a
mostly-static scene; reconstruction needs translation parallax (tripod
shots: solve_tripod); Brown-Conrady k1,k2,p1,p2 only; scale unobservable
until set_scale; >=6 known points (>=4 planar); BVH/TRC/CSV, no C3D."""


# ------------------------------------------------- track editing (Clip Editor)
def _as_track_list(tracks):
    """Accept {name: MarkerTrack}, [MarkerTrack] or one MarkerTrack."""
    if isinstance(tracks, MarkerTrack):
        return [tracks]
    if isinstance(tracks, dict):
        return list(tracks.values())
    out = list(tracks)
    for t in out:
        if not isinstance(t, MarkerTrack):
            raise TypeError(f"expected MarkerTrack, got {type(t).__name__}")
    return out


def join_tracks(a, b, name=None):
    """Join two tracks of the same feature (Blender: Join Tracks).

    Frames present in both keep the higher-score point; frames only in
    one are carried over. Result is sorted by frame. Use when a marker
    was re-seeded after occlusion and must become one solve track.
    """
    for t in (a, b):
        if not isinstance(t, MarkerTrack):
            raise TypeError(f"join_tracks needs MarkerTracks, got {type(t).__name__}")
    by_frame = {}
    for t in (a, b):
        for p in t.points:
            old = by_frame.get(p.frame)
            if old is None or (p.position is not None and
                               (old.position is None or p.score > old.score)):
                by_frame[p.frame] = TrackPoint(p.frame, p.position,
                                               p.score, p.status)
    return MarkerTrack(name or a.name,
                       [by_frame[f] for f in sorted(by_frame)])


def track_stats(tracks):
    """Per-track + overall quality stats for a solve cleanup decision.

    Each track: frames, tracked, coverage, mean_score, longest_gap,
    mean_step_px / max_step_px (frame-to-frame motion; a huge max step
    flags a swapped identity). Overall adds counts and mean coverage.
    """
    rows = []
    for t in _as_track_list(tracks):
        pts = sorted(t.points, key=lambda p: p.frame)
        tracked = [p for p in pts if p.position is not None]
        steps = [math.dist(p.position, q.position)
                 for p, q in zip(tracked, tracked[1:])
                 if q.frame == p.frame + 1]
        gap = longest = 0
        for p in pts:
            gap = gap + 1 if p.position is None else 0
            longest = max(longest, gap)
        rows.append({
            "name": t.name, "frames": len(pts), "tracked": len(tracked),
            "coverage": round(len(tracked) / len(pts), 4) if pts else 0.0,
            "mean_score": round(t.mean_score, 4),
            "longest_gap": longest,
            "mean_step_px": round(sum(steps) / len(steps), 3) if steps else 0.0,
            "max_step_px": round(max(steps), 3) if steps else 0.0,
            "first_frame": tracked[0].frame if tracked else None,
            "last_frame": tracked[-1].frame if tracked else None})
    return {"tracks": rows, "count": len(rows),
            "mean_coverage": round(sum(r["coverage"] for r in rows) / len(rows), 4)
            if rows else 0.0,
            "total_tracked": sum(r["tracked"] for r in rows)}


def cleanup_tracks(tracks, *, min_tracked=8, min_coverage=0.0,
                   min_mean_score=0.0, max_step_px=None):
    """Drop weak tracks before a solve (Blender: Clean Up Tracks).

    Keeps tracks with at least ``min_tracked`` tracked frames,
    ``coverage >= min_coverage``, ``mean_score >= min_mean_score`` and
    (if given) no single-frame jump over ``max_step_px``. Returns
    ``{"kept": [...], "dropped": [{"name", "reasons": [...]}]}`` so the
    agent sees exactly why each track was removed; inputs untouched.
    """
    if min_tracked < 0 or not 0.0 <= min_coverage <= 1.0:
        raise ValueError("min_tracked >= 0 and min_coverage in 0..1 required")
    track_list = _as_track_list(tracks)
    stats = track_stats(track_list)["tracks"]  # positional: names may repeat
    kept, dropped = [], []
    for t, s in zip(track_list, stats):
        reasons = []
        if s["tracked"] < min_tracked:
            reasons.append(f"tracked {s['tracked']} < {min_tracked}")
        if s["coverage"] < min_coverage:
            reasons.append(f"coverage {s['coverage']} < {min_coverage}")
        if s["mean_score"] < min_mean_score:
            reasons.append(f"mean_score {s['mean_score']} < {min_mean_score}")
        if max_step_px is not None and s["max_step_px"] > max_step_px:
            reasons.append(f"max_step_px {s['max_step_px']} > {max_step_px}")
        if reasons:
            dropped.append({"name": t.name, "reasons": reasons})
        else:
            kept.append(t)
    return {"kept": kept, "dropped": dropped}
