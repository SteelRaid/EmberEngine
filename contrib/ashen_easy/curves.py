"""Easy Bezier curves, route lines and extruded profiles for Ashen (Z-up).

For an AI (or human) directing a shot -- paths, roads, rails, signs::

    from curves import cubic_bezier, route, extrude_profile, text_3d

    arc = cubic_bezier((0, 0, 0), (0, 4, 3), (6, 4, 3), (6, 0, 0))
    points = arc.sample(33)              # [(x, y, z), ...]
    middle = arc.point_at_distance(arc.length() / 2)

    road = route([(0, 0), (8, 2), (14, 9)], smooth=True)   # 2D = ground (x, y, 0)
    print(road.length, road.point_at(5))                    # 5 m along the road
    ribbon = road.ribbon(width=3)        # flat MeshData, ready to render
    pipe = road.tube(radius=0.15)        # round MeshData along the route
    dashes = road.dashes(dash=2, gap=1)  # centre-line dash polylines

    # A profile is a 2D outline in (x, z) -- the same convention as
    # ashen_core.geometry.prism -- extruded along Y, centred on y=0:
    sign = extrude_profile([(-1, 0), (1, 0), (1, 2), (0, 3), (-1, 2)], depth=0.2)
    mesh = sign.to_ashen_mesh()          # real ashen_core Mesh (lazy import)

    title = text_3d("ASHEN", size=2, depth=0.4)   # spec, see below
    box = title.placeholder_mesh()       # bounding slab so layout can proceed
    glyphs = title.mesh()                # REAL extruded glyphs (text3d.py)

Conventions: metres, Z-up, ground at z=0.  Curve/route points may be
``(x, y)`` (ground plane, z=0) or ``(x, y, z)``.  Profile points are
``(x, z)`` vertical outlines, matching the core ``prism``.

Honest limits: this module is *data only* -- no modelling GUI, no 2D
drawing.  ``text_3d`` returns a validated *spec* (estimated bounds +
a bounding-slab placeholder mesh); ``spec.mesh()`` builds the real
extruded glyphs via ``text3d.py`` (font outlines, holes, bevel).  Extruded profiles
must be simple (non-self-intersecting) polygons without holes; concave
outlines are supported (ear-clipped caps).  Curve length/bounds are
numeric (dense sampling), accurate for directing, not CAD.
Stdlib only; numpy/ashen_core are imported lazily by ``to_ashen_mesh``.
"""
from __future__ import annotations

import difflib
import math
from dataclasses import dataclass

__all__ = [
    "CurveError", "BezierCurve", "RouteLine", "MeshData", "Text3DSpec",
    "bezier", "quadratic_bezier", "cubic_bezier", "bezier_points",
    "curve_through", "route",
    "extrude_profile", "sweep_profile", "rectangle_profile", "circle_profile",
    "text_3d", "cheat_sheet",
]


class CurveError(ValueError):
    """A mistake with the fix written into the message."""


# ---------------------------------------------------------------- helpers
def _num(value, name, lo=None, hi=None, strict_lo=False):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise CurveError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(value):
        raise CurveError(f"{name} must be finite, got {value!r}")
    if lo is not None and (value <= lo if strict_lo else value < lo):
        raise CurveError(f"{name} must be {'>' if strict_lo else '>='} {lo}, got {value}")
    if hi is not None and value > hi:
        raise CurveError(f"{name} must be <= {hi}, got {value}")
    return value


def _count(value, name, lo):
    if isinstance(value, bool) or int(value) != value:
        raise CurveError(f"{name} must be a whole number >= {lo}, got {value!r}")
    value = int(value)
    if value < lo:
        raise CurveError(f"{name} must be >= {lo}, got {value}")
    return value


def _vec3(value, name="point"):
    """(x, y) -> ground point (x, y, 0); (x, y, z) -> itself."""
    try:
        parts = [float(v) for v in value]
    except (TypeError, ValueError) as exc:
        raise CurveError(f"{name} must be (x, y) or (x, y, z) numbers, got {value!r}") from exc
    if len(parts) == 2:
        parts.append(0.0)
    if len(parts) != 3 or not all(math.isfinite(v) for v in parts):
        raise CurveError(f"{name} must be (x, y) or (x, y, z) finite numbers, got {value!r}")
    return tuple(parts)


def _vec2(value, name="profile point"):
    try:
        x, z = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise CurveError(f"{name} must be two numbers (x, z), got {value!r}") from exc
    if not (math.isfinite(x) and math.isfinite(z)):
        raise CurveError(f"{name} must be finite, got {value!r}")
    return (x, z)


def _add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])
def _len(a): return math.sqrt(_dot(a, a))


def _unit(a, name="direction"):
    n = _len(a)
    if n < 1e-12:
        raise CurveError(f"{name} has no direction (zero length); "
                         "move the points apart")
    return _mul(a, 1.0 / n)


def _bounds(points):
    xs, ys, zs = zip(*points)
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def _core_mesh_class():
    """``Mesh`` from the SAME module object the rest of ashen_easy uses,
    so ``isinstance(mesh, scene_easy.Mesh)`` holds and core ``Scene.add``
    accepts it whichever import path loaded the core (installed
    ``ashen_core`` vs the ``_ashen_core_real`` file fallback).

    Loading ``scene.py`` under a private module name here would create a
    second, incompatible copy of every core class (cloth delegates to
    this, so it inherited the mismatch).  Only when no sibling
    ``scene_easy`` is importable do we load the real file ourselves --
    under scene_easy's canonical fallback name, reusing any copy already
    in ``sys.modules`` instead of re-executing it.
    """
    import sys

    loaded = sys.modules.get("_ashen_core_real.scene")
    if loaded is not None and hasattr(loaded, "Mesh"):
        return loaded.Mesh
    for loader in (lambda: __import__(__package__ + ".scene_easy",
                                      fromlist=["Mesh"]),
                   lambda: __import__("scene_easy")):
        try:
            scene_easy = loader()
        except Exception:
            continue
        module = sys.modules.get(scene_easy.Scene.__module__)
        if module is not None and hasattr(module, "Mesh"):
            return module.Mesh
        if hasattr(scene_easy, "Mesh"):
            return scene_easy.Mesh
    try:
        from ashen_core.scene import Mesh
        return Mesh
    except ImportError:
        pass
    import importlib.util
    import os
    import types

    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [os.environ["ASHEN_CORE_SRC"]] if os.environ.get("ASHEN_CORE_SRC") else []
    candidates += [os.path.join(here, "..", "..", "Ashen Core", "src", "ashen_core"),
                   os.path.join(here, "..", "..", "src", "ashen_core")]
    candidates += [os.path.join(p or ".", "ashen_core") for p in sys.path]
    for cand in candidates:
        cand = os.path.normpath(cand)
        scene_py = os.path.join(cand, "scene.py")
        if os.path.isfile(scene_py):
            pkg = types.ModuleType("_ashen_core_real")
            pkg.__path__ = [cand]
            sys.modules.setdefault("_ashen_core_real", pkg)
            spec = importlib.util.spec_from_file_location(
                "_ashen_core_real.scene", scene_py)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod.Mesh
    raise ImportError(
        "could not find the real ashen_core package; pip install it, set "
        "PYTHONPATH to its 'Ashen Core/src' folder, or keep this "
        "contrib/ashen_easy folder inside the ashen-engine repo. "
        "The vertices/faces data is unaffected.")


# ---------------------------------------------------------------- mesh data
@dataclass(frozen=True)
class MeshData:
    """Plain triangle data: ``vertices`` [(x,y,z)] + ``faces`` [(i,j,k)].

    The same shape ``ashen_core.geometry.triangles(vertices, faces)``
    takes, so it drops straight into the real renderer via
    :meth:`to_ashen_mesh` -- or into any other exporter as-is.
    """
    vertices: tuple
    faces: tuple
    name: str = ""

    def __post_init__(self):
        verts = tuple(_vec3(v, "vertex") for v in self.vertices)
        faces = []
        for face in self.faces:
            try:
                tri = tuple(int(i) for i in face)
            except (TypeError, ValueError) as exc:
                raise CurveError(f"face must be three vertex indices, got {face!r}") from exc
            if len(tri) != 3 or any(i < 0 or i >= len(verts) for i in tri):
                raise CurveError(
                    f"face {face!r} is outside the {len(verts)} vertices; "
                    "indices are zero-based")
            a, b, c = (verts[i] for i in tri)
            if _len(_cross(_sub(b, a), _sub(c, a))) < 1e-14:
                raise CurveError(f"face {face!r} is degenerate (zero area); "
                                 "check for duplicate/collinear vertices")
            faces.append(tri)
        if not verts or not faces:
            raise CurveError("MeshData needs at least one vertex and one face")
        object.__setattr__(self, "vertices", verts)
        object.__setattr__(self, "faces", tuple(faces))

    @property
    def vertex_count(self): return len(self.vertices)

    @property
    def face_count(self): return len(self.faces)

    def bounds(self):
        """((min_x, min_y, min_z), (max_x, max_y, max_z))."""
        return _bounds(self.vertices)

    def flat_normals(self):
        """One unit normal per face, following the face winding."""
        out = []
        for a, b, c in (tuple(self.vertices[i] for i in f) for f in self.faces):
            out.append(_unit(_cross(_sub(b, a), _sub(c, a)), "face normal"))
        return out

    def expanded_positions(self):
        """Vertices expanded in draw order (3 per face), like core Mesh."""
        return tuple(self.vertices[i] for f in self.faces for i in f)

    def signed_volume(self):
        """Positive when faces wind outward (closed meshes only)."""
        total = 0.0
        for f in self.faces:
            a, b, c = (self.vertices[i] for i in f)
            total += _dot(a, _cross(b, c)) / 6.0
        return total

    def translated(self, offset):
        off = _vec3(offset, "offset")
        return MeshData(tuple(_add(v, off) for v in self.vertices),
                        self.faces, self.name)

    def merged(self, other, name=None):
        if not isinstance(other, MeshData):
            raise CurveError(f"merged() needs another MeshData, got {other!r}")
        base = len(self.vertices)
        return MeshData(self.vertices + other.vertices,
                        self.faces + tuple(tuple(i + base for i in f)
                                           for f in other.faces),
                        self.name if name is None else name)

    def to_dict(self):
        return {"name": self.name,
                "vertices": [list(v) for v in self.vertices],
                "faces": [list(f) for f in self.faces]}

    def to_ashen_mesh(self):
        """Real ``ashen_core`` Mesh (flat-shaded). Lazy numpy/core import.

        Falls back to loading the real ``scene.py`` beside this repo
        (``ashen_core/__init__`` pulls the moderngl renderer; scene.py
        itself only needs numpy), exactly like the sibling easy modules.
        """
        try:
            import numpy as np
        except ImportError as exc:
            raise ImportError("to_ashen_mesh needs numpy: pip install numpy; "
                              "the vertices/faces data works without it") from exc
        normals = self.flat_normals()
        pos, nor = [], []
        for face, normal in zip(self.faces, normals):
            for i in face:
                pos.append(self.vertices[i])
                nor.append(normal)
        pos = np.asarray(pos, dtype="f4")
        nor = np.asarray(nor, dtype="f4")
        return _core_mesh_class()(pos, nor)


# ---------------------------------------------------------------- Bezier
@dataclass(frozen=True)
class BezierCurve:
    """A Bezier curve of any degree >= 1 through its control points.

    Only the first/last control points lie on the curve; the rest pull
    it.  ``t`` runs 0 (start) to 1 (end) -- note equal t steps are not
    equal distances; use :meth:`sample_evenly` / :meth:`point_at_distance`
    for constant-speed motion.
    """
    control_points: tuple

    def __post_init__(self):
        pts = tuple(_vec3(p, f"control point {i}")
                    for i, p in enumerate(self.control_points))
        if len(pts) < 2:
            raise CurveError("a Bezier curve needs at least 2 control points "
                             "(start, end); quadratic takes 3, cubic takes 4")
        object.__setattr__(self, "control_points", pts)

    @property
    def degree(self): return len(self.control_points) - 1

    @property
    def start(self): return self.control_points[0]

    @property
    def end(self): return self.control_points[-1]

    def point(self, t):
        """Point at parameter t in [0, 1] (de Casteljau)."""
        t = _num(t, "t", 0.0, 1.0)
        pts = list(self.control_points)
        while len(pts) > 1:
            pts = [_add(_mul(a, 1 - t), _mul(b, t))
                   for a, b in zip(pts, pts[1:])]
        return pts[0]

    def derivative(self, t):
        """Raw dP/dt (direction * speed); zero at a cusp."""
        t = _num(t, "t", 0.0, 1.0)
        pts = self.control_points
        if len(pts) == 2:
            return _sub(pts[1], pts[0])
        diffs = [_mul(_sub(b, a), len(pts) - 1) for a, b in zip(pts, pts[1:])]
        return BezierCurve(tuple(diffs)).point(t)

    def tangent(self, t):
        """Unit direction of travel at t."""
        d = self.derivative(t)
        if _len(d) >= 1e-12:
            return _unit(d, "tangent")
        # Cusp / coincident handles: fall back to a nearby secant.
        eps = 1e-4
        lo, hi = max(0.0, t - eps), min(1.0, t + eps)
        return _unit(_sub(self.point(hi), self.point(lo)),
                     "tangent (curve does not move here)")

    def sample(self, count=33):
        """``count`` points from start to end inclusive (equal t steps)."""
        count = _count(count, "count", 2)
        return [self.point(i / (count - 1)) for i in range(count)]

    def length(self, samples=256):
        """Arc length in metres (numeric, dense polyline)."""
        pts = self.sample(_count(samples, "samples", 2))
        return sum(_len(_sub(b, a)) for a, b in zip(pts, pts[1:]))

    def _arc_table(self, samples=512):
        pts = self.sample(samples)
        dists = [0.0]
        for a, b in zip(pts, pts[1:]):
            dists.append(dists[-1] + _len(_sub(b, a)))
        return pts, dists

    def point_at_distance(self, distance):
        """Point ``distance`` metres along the curve (clamped to ends)."""
        distance = _num(distance, "distance")
        pts, dists = self._arc_table()
        if distance <= 0:
            return pts[0]
        if distance >= dists[-1]:
            return pts[-1]
        import bisect
        i = bisect.bisect_right(dists, distance)
        span = dists[i] - dists[i - 1] or 1.0
        f = (distance - dists[i - 1]) / span
        return _add(_mul(pts[i - 1], 1 - f), _mul(pts[i], f))

    def sample_evenly(self, count=33):
        """``count`` points equally spaced by arc length (constant speed)."""
        count = _count(count, "count", 2)
        total = self.length()
        return [self.point_at_distance(total * i / (count - 1))
                for i in range(count)]

    def split(self, t=0.5):
        """Split at t into (left, right) curves meeting at point(t)."""
        t = _num(t, "t", 0.0, 1.0)
        left, right, pts = [], [], list(self.control_points)
        while True:
            left.append(pts[0])
            right.append(pts[-1])
            if len(pts) == 1:
                break
            pts = [_add(_mul(a, 1 - t), _mul(b, t))
                   for a, b in zip(pts, pts[1:])]
        return BezierCurve(tuple(left)), BezierCurve(tuple(reversed(right)))

    def bounds(self, samples=200):
        """Approximate ((min...), (max...)) from dense sampling."""
        return _bounds(self.sample(_count(samples, "samples", 2)))


def bezier(control_points):
    """Bezier curve from any list of >= 2 control points."""
    return BezierCurve(tuple(control_points))


def quadratic_bezier(start, control, end):
    """One-handle curve: start -> pulled toward control -> end."""
    return BezierCurve((start, control, end))


def cubic_bezier(start, handle1, handle2, end):
    """Two-handle curve (the usual path/camera-move shape)."""
    return BezierCurve((start, handle1, handle2, end))


def bezier_points(control_points, count=33):
    """Shortcut: sampled points of a Bezier, no curve object."""
    return bezier(control_points).sample(count)


def curve_through(points, closed=False, tension=0.5):
    """Smooth curve *through* every point, as a list of cubic Beziers.

    Catmull-Rom spline converted segment-by-segment.  ``tension`` 0
    gives straight-ish segments, 0.5 is the classic smooth route, 1 is
    loose/overshooting.  ``closed=True`` loops back to the first point.
    """
    pts = [_vec3(p, f"point {i}") for i, p in enumerate(points)]
    tension = _num(tension, "tension", 0.0, 1.0)
    need = 3 if closed else 2
    if len(pts) < need:
        raise CurveError(f"curve_through needs at least {need} points"
                         f"{' for a closed loop' if closed else ''}, got {len(pts)}")
    if closed:
        ext = [pts[-1]] + pts + [pts[0], pts[1]]
        spans = range(1, len(pts) + 1)
    else:
        ext = [pts[0]] + pts + [pts[-1]]
        spans = range(1, len(pts))
    k = tension / 3.0
    curves = []
    for i in spans:
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        c1 = _add(p1, _mul(_sub(p2, p0), k))
        c2 = _sub(p2, _mul(_sub(p3, p1), k))
        curves.append(BezierCurve((p1, c1, c2, p2)))
    return curves


# ---------------------------------------------------------------- routes
@dataclass(frozen=True)
class RouteLine:
    """A polyline route: measured, walkable, renderable as ribbon/tube.

    Build directly from points, or via :func:`route` with
    ``smooth=True`` to bend it through the waypoints.  ``closed=True``
    joins the last point back to the first (a lap / ring road).
    """
    points: tuple
    closed: bool = False

    def __post_init__(self):
        pts = []
        for i, p in enumerate(self.points):
            p = _vec3(p, f"route point {i}")
            if not pts or _len(_sub(p, pts[-1])) > 1e-12:
                pts.append(p)
        if self.closed and len(pts) > 1 and _len(_sub(pts[0], pts[-1])) <= 1e-12:
            pts.pop()
        need = 3 if self.closed else 2
        if len(pts) < need:
            raise CurveError(
                f"a route needs at least {need} distinct points"
                f"{' for a closed loop' if self.closed else ''}, got {len(pts)}; "
                "duplicate neighbouring points do not count")
        object.__setattr__(self, "points", tuple(pts))
        object.__setattr__(self, "closed", bool(self.closed))

    # -- measurement ---------------------------------------------------
    def _walk(self):
        """(points, cumulative distances) including the closing leg."""
        pts = list(self.points) + ([self.points[0]] if self.closed else [])
        dists = [0.0]
        for a, b in zip(pts, pts[1:]):
            dists.append(dists[-1] + _len(_sub(b, a)))
        return pts, dists

    @property
    def length(self):
        return self._walk()[1][-1]

    def bounds(self):
        return _bounds(self.points)

    def segments(self):
        """Per-leg dicts: from/to/length/yaw_degrees/pitch_degrees.

        Yaw is measured from +X toward +Y (0 = east, 90 = north);
        pitch is positive climbing.
        """
        pts, _ = self._walk()
        out = []
        for a, b in zip(pts, pts[1:]):
            d = _sub(b, a)
            out.append({
                "from": a, "to": b, "length": _len(d),
                "yaw_degrees": math.degrees(math.atan2(d[1], d[0])),
                "pitch_degrees": math.degrees(
                    math.atan2(d[2], math.hypot(d[0], d[1]))),
            })
        return out

    def point_at(self, distance):
        """Point ``distance`` metres along the route.

        Open routes clamp to the ends; closed routes wrap around.
        """
        distance = _num(distance, "distance")
        pts, dists = self._walk()
        total = dists[-1]
        if self.closed:
            distance %= total
        else:
            distance = min(max(distance, 0.0), total)
        import bisect
        i = min(bisect.bisect_right(dists, distance), len(pts) - 1)
        span = dists[i] - dists[i - 1] or 1.0
        f = (distance - dists[i - 1]) / span
        return _add(_mul(pts[i - 1], 1 - f), _mul(pts[i], f))

    def at(self, fraction):
        """Point at a fraction of the route: 0 = start, 1 = end/lap."""
        return self.point_at(_num(fraction, "fraction", 0.0, 1.0) * self.length)

    def direction_at(self, distance):
        """Unit direction of travel ``distance`` metres along."""
        eps = min(1e-3, self.length / 1000.0) or 1e-3
        a = self.point_at(distance - eps) if not self.closed else \
            self.point_at(distance - eps)
        b = self.point_at(distance + eps)
        if not self.closed:
            d = _num(distance, "distance")
            if d <= 0:
                a, b = self.points[0], self.point_at(eps)
            elif d >= self.length:
                a, b = self.point_at(self.length - eps), self.points[-1]
        return _unit(_sub(b, a), "route direction")

    def sample(self, count):
        """``count`` points equally spaced by distance.

        Open: includes both ends.  Closed: ``count`` points around the
        lap with no duplicated seam point.
        """
        count = _count(count, "count", 2)
        if self.closed:
            return [self.point_at(self.length * i / count) for i in range(count)]
        return [self.point_at(self.length * i / (count - 1))
                for i in range(count)]

    def sample_spacing(self, spacing):
        """Points every ``spacing`` metres, always including the end."""
        spacing = _num(spacing, "spacing", 0.0, strict_lo=True)
        n = int(self.length // spacing)
        pts = [self.point_at(spacing * i) for i in range(n + 1)]
        if self.closed:
            return pts
        if _len(_sub(pts[-1], self.points[-1])) > 1e-9:
            pts.append(self.points[-1])
        return pts

    def dashes(self, dash=2.0, gap=1.0, offset=0.0):
        """Centre-line dashes: list of polylines, ``dash`` on, ``gap`` off."""
        dash = _num(dash, "dash", 0.0, strict_lo=True)
        gap = _num(gap, "gap", 0.0)
        offset = _num(offset, "offset", 0.0)
        pts, dists = self._walk()
        total = dists[-1]
        out, start = [], offset
        while start < total - 1e-12:
            end = min(start + dash, total)
            line = [self.point_at(start)]
            line += [p for p, d in zip(pts, dists) if start < d < end]
            line.append(self.point_at(end))
            deduped = [line[0]]
            for p in line[1:]:
                if _len(_sub(p, deduped[-1])) > 1e-12:
                    deduped.append(p)
            if len(deduped) >= 2:
                out.append(deduped)
            start = end + gap
            if gap == 0:
                break
        return out

    # -- renderable data -------------------------------------------------
    def ribbon(self, width=3.0, lift=0.02):
        """Flat horizontal ribbon MeshData (road/path surface).

        ``lift`` raises it above the route points so it does not
        z-fight the ground.  Sharp corners can pinch the inside edge;
        smooth the route or add waypoints if that shows.
        """
        width = _num(width, "width", 0.0, strict_lo=True)
        lift = _num(lift, "lift")
        pts = list(self.points)
        n = len(pts)
        verts = []
        for i, p in enumerate(pts):
            prev_p = pts[i - 1] if (i > 0 or self.closed) else pts[0]
            next_p = pts[(i + 1) % n] if (i < n - 1 or self.closed) else pts[-1]
            d = _sub(next_p, prev_p)
            flat = (d[0], d[1], 0.0)
            right = _unit(_cross(_unit(flat, "ribbon direction "
                                        "(route goes straight up here)"),
                                 (0, 0, 1)), "ribbon right") \
                if _len(flat) > 1e-12 else (1.0, 0.0, 0.0)
            base = (p[0], p[1], p[2] + lift)
            verts.append(_sub(base, _mul(right, width / 2)))   # left
            verts.append(_add(base, _mul(right, width / 2)))   # right
        faces = []
        legs = n if self.closed else n - 1
        for i in range(legs):
            a, b = 2 * i, 2 * i + 1
            c, d = 2 * ((i + 1) % n) + 1, 2 * ((i + 1) % n)
            faces += [(a, b, c), (a, c, d)]
        return MeshData(tuple(verts), tuple(faces), name="route-ribbon")

    def tube(self, radius=0.15, sides=8, capped=True):
        """Round tube MeshData swept along the route (pipe/rail/cable)."""
        radius = _num(radius, "radius", 0.0, strict_lo=True)
        sides = _count(sides, "sides", 3)
        profile = circle_profile(radius, sides)
        pts = list(self.points) + ([self.points[0]] if self.closed else [])
        return sweep_profile(profile, pts, capped=capped and not self.closed,
                             name="route-tube")


def route(points, smooth=False, samples_per_segment=16, closed=False,
          tension=0.5):
    """Build a :class:`RouteLine` from waypoints.

    ``smooth=True`` bends a Catmull-Rom curve through every waypoint
    (``samples_per_segment`` points per leg); otherwise straight legs.
    """
    pts = [_vec3(p, f"waypoint {i}") for i, p in enumerate(points)]
    if not smooth:
        return RouteLine(tuple(pts), closed=closed)
    samples_per_segment = _count(samples_per_segment, "samples_per_segment", 1)
    sampled = []
    for curve in curve_through(pts, closed=closed, tension=tension):
        leg = curve.sample(samples_per_segment + 1)
        sampled.extend(leg[:-1] if sampled else leg)
    if not closed:
        sampled.append(pts[-1])
    return RouteLine(tuple(sampled), closed=closed)


# ---------------------------------------------------------------- profiles
def rectangle_profile(width, height, center=(0.0, None)):
    """CCW (x, z) rectangle; base at z=0 unless center z is given."""
    width = _num(width, "width", 0.0, strict_lo=True)
    height = _num(height, "height", 0.0, strict_lo=True)
    cx, cz = center
    cx = _num(cx, "center x")
    cz = height / 2 if cz is None else _num(cz, "center z")
    x0, x1, z0, z1 = cx - width / 2, cx + width / 2, cz - height / 2, cz + height / 2
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def circle_profile(radius, sides=24, center=(0.0, 0.0)):
    """CCW (x, z) regular polygon approximating a circle."""
    radius = _num(radius, "radius", 0.0, strict_lo=True)
    sides = _count(sides, "sides", 3)
    cx, cz = _vec2(center, "center")
    return [(cx + radius * math.cos(math.tau * i / sides),
             cz + radius * math.sin(math.tau * i / sides))
            for i in range(sides)]


def _clean_profile(profile):
    pts = []
    for i, p in enumerate(profile):
        p = _vec2(p, f"profile point {i}")
        if not pts or math.dist(p, pts[-1]) > 1e-12:
            pts.append(p)
    if len(pts) > 1 and math.dist(pts[0], pts[-1]) <= 1e-12:
        pts.pop()
    if len(pts) < 3:
        raise CurveError(f"a profile needs at least 3 distinct (x, z) points, "
                         f"got {len(pts)}; e.g. rectangle_profile(2, 1)")
    # Self-crossing first: a bow-tie has zero signed area, so checking
    # area first would misreport it as collinear (wave22 breadth10).
    _check_simple(pts)
    # Signed area in the (x, z) plane; normalise to CCW.
    area2 = sum(x1 * z2 - x2 * z1
                for (x1, z1), (x2, z2) in zip(pts, pts[1:] + pts[:1]))
    if abs(area2) < 1e-14:
        raise CurveError("profile has zero area (points are collinear); "
                         "give it width and height")
    if area2 < 0:
        pts.reverse()
    return pts


def _orient2(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _check_simple(pts):
    n = len(pts)
    if len(set(pts)) != n:
        raise CurveError("profile repeats a point; each outline point may "
                         "appear once (do not close it by repeating the first)")
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue  # adjacent legs share a corner legitimately
            c, d = pts[j], pts[(j + 1) % n]
            o1, o2 = _orient2(a, b, c), _orient2(a, b, d)
            o3, o4 = _orient2(c, d, a), _orient2(c, d, b)
            if ((o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)
                    and min(abs(o1), abs(o2), abs(o3), abs(o4)) > 1e-14):
                raise CurveError(
                    f"profile outline crosses itself near leg {i} and leg {j}; "
                    "trace the outline in order around the shape, without "
                    "jumping across it")


def _triangulate(pts):
    """Ear-clip a CCW simple polygon -> index triples (profile order)."""
    idx = list(range(len(pts)))
    # Drop collinear corners from triangulation (vertices stay in output).
    changed = True
    while changed and len(idx) > 3:
        changed = False
        for k in range(len(idx)):
            a, b, c = pts[idx[k - 1]], pts[idx[k]], pts[idx[(k + 1) % len(idx)]]
            if abs(_orient2(a, b, c)) < 1e-14:
                del idx[k]
                changed = True
                break
    faces, guard = [], 0
    while len(idx) > 3:
        guard += 1
        if guard > 100 * len(pts) ** 2:
            raise CurveError("could not triangulate this profile; check the "
                             "outline is a simple polygon without holes")
        clipped = False
        for k in range(len(idx)):
            ia, ib, ic = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = pts[ia], pts[ib], pts[ic]
            if _orient2(a, b, c) <= 1e-14:
                continue  # reflex or collinear: not an ear tip
            if any(j not in (ia, ib, ic)
                   and _orient2(a, b, pts[j]) >= -1e-14
                   and _orient2(b, c, pts[j]) >= -1e-14
                   and _orient2(c, a, pts[j]) >= -1e-14 for j in idx):
                continue  # another point inside/on the ear
            faces.append((ia, ib, ic))
            del idx[k]
            clipped = True
            break
        if not clipped:
            raise CurveError("could not triangulate this profile; check the "
                             "outline is a simple polygon without holes")
    faces.append(tuple(idx))
    return faces


def extrude_profile(profile, depth=0.2, at=(0, 0, 0), name="extruded-profile"):
    """Extrude an (x, z) outline along Y into closed MeshData.

    Centred on y=0 (front face at ``-depth/2``, like core ``prism``),
    then moved by ``at``.  Concave outlines work; holes and
    self-crossing outlines are rejected with a fix.  Winding is
    normalised, so CW and CCW input give the same outward faces.
    """
    depth = _num(depth, "depth", 0.0, strict_lo=True)
    pts = _clean_profile(profile)
    n = len(pts)
    verts = ([(x, -depth / 2, z) for x, z in pts]
             + [(x, depth / 2, z) for x, z in pts])
    faces = []
    for a, b, c in _triangulate(pts):
        faces.append((a, b, c))                    # front, normal -Y
        faces.append((n + a, n + c, n + b))        # back, normal +Y
    for i in range(n):
        j = (i + 1) % n
        faces += [(i, n + j, j), (i, n + i, n + j)]
    mesh = MeshData(tuple(verts), tuple(faces), name=name)
    offset = _vec3(at, "at")
    return mesh.translated(offset) if offset != (0.0, 0.0, 0.0) else mesh


def sweep_profile(profile, path, capped=True, name="swept-profile"):
    """Sweep an (side, up) profile along a path into MeshData.

    The profile's first coordinate runs to the right of travel, the
    second up -- so ``rectangle_profile(3, 0.1)`` swept along a route
    is a road slab, and ``circle_profile(0.15)`` is a pipe.  ``path``
    is a point list or a :class:`RouteLine`.  Frames keep world Z as
    up where possible (no banking/twist control).
    """
    pts = _clean_profile(profile)
    if isinstance(path, RouteLine):
        path_pts = list(path.points) + ([path.points[0]] if path.closed else [])
        capped = capped and not path.closed
    else:
        path_pts = [_vec3(p, f"path point {i}") for i, p in enumerate(path)]
    deduped = [path_pts[0]] if path_pts else []
    for p in path_pts[1:]:
        if _len(_sub(p, deduped[-1])) > 1e-12:
            deduped.append(p)
    if len(deduped) < 2:
        raise CurveError("sweep_profile needs a path of at least 2 distinct points")
    path_pts = deduped
    n, m = len(pts), len(path_pts)
    verts = []
    for k, p in enumerate(path_pts):
        prev_p = path_pts[max(k - 1, 0)]
        next_p = path_pts[min(k + 1, m - 1)]
        tangent = _unit(_sub(next_p, prev_p), "path direction")
        ref = (0, 0, 1) if abs(tangent[2]) < 0.999 else (1, 0, 0)
        right = _unit(_cross(tangent, ref), "profile right")
        up = _cross(right, tangent)
        verts += [_add(p, _add(_mul(right, u), _mul(up, v))) for u, v in pts]
    faces = []
    for k in range(m - 1):
        for i in range(n):
            j = (i + 1) % n
            a, b = k * n + i, k * n + j
            c, d = (k + 1) * n + j, (k + 1) * n + i
            faces += [(a, c, b), (a, d, c)]
    if capped:
        last = (m - 1) * n
        for a, b, c in _triangulate(pts):
            faces.append((a, b, c))                        # start cap
            faces.append((last + a, last + c, last + b))   # end cap
    return MeshData(tuple(verts), tuple(faces), name=name)


# ---------------------------------------------------------------- text 3D
_ALIGN = ("left", "center", "right")
_NARROW = set("iljtfI.,:;!|'`")
_WIDE = set("mwMW@%")


@dataclass(frozen=True)
class Text3DSpec:
    """Placeholder spec for 3D text -- layout data, NOT modelled glyphs.

    There is deliberately no font loading or letter modelling here.
    The spec validates and records everything a future glyph engine
    needs (text, size, depth, font name, alignment, spacing, bevel),
    estimates the occupied bounds, and provides a bounding-slab
    placeholder mesh so scenes can be blocked out and framed today.
    ``is_placeholder`` is always True; never present the slab as text.
    """
    text: str
    size: float = 1.0        # cap height of one line, metres
    depth: float = 0.2       # extrusion depth along Y, metres
    font: str | None = None  # recorded name only; nothing is loaded
    align: str = "center"
    letter_spacing: float = 0.0
    line_spacing: float = 1.2
    bevel: float = 0.0       # recorded only; placeholder has sharp edges
    at: tuple = (0, 0, 0)    # anchor: align point, base of first line

    def __post_init__(self):
        if not isinstance(self.text, str) or not self.text.strip():
            raise CurveError("text_3d needs non-empty text, e.g. text_3d('ASHEN')")
        object.__setattr__(self, "size",
                           _num(self.size, "size", 0.0, strict_lo=True))
        object.__setattr__(self, "depth",
                           _num(self.depth, "depth", 0.0, strict_lo=True))
        object.__setattr__(self, "letter_spacing",
                           _num(self.letter_spacing, "letter_spacing", 0.0))
        object.__setattr__(self, "line_spacing",
                           _num(self.line_spacing, "line_spacing", 0.0,
                                strict_lo=True))
        object.__setattr__(self, "bevel", _num(self.bevel, "bevel", 0.0))
        align = str(self.align).strip().lower()
        if align not in _ALIGN:
            near = difflib.get_close_matches(align, _ALIGN, n=1)
            raise CurveError(f"align must be one of {_ALIGN}, got {self.align!r}"
                             + (f"; did you mean {near[0]!r}?" if near else ""))
        object.__setattr__(self, "align", align)
        if self.font is not None and not str(self.font).strip():
            raise CurveError("font must be a font name or None (recorded only; "
                             "no font is loaded by the placeholder)")
        object.__setattr__(self, "at", _vec3(self.at, "at"))

    @property
    def is_placeholder(self): return True

    @property
    def status(self): return "placeholder"

    @property
    def lines(self): return self.text.split("\n")

    def _line_width(self, line):
        advance = 0.0
        for ch in line:
            if ch == " ":
                advance += 0.35
            elif ch in _NARROW:
                advance += 0.32
            elif ch in _WIDE:
                advance += 0.92
            elif ch.isupper() or ch.isdigit():
                advance += 0.72
            else:
                advance += 0.60
        spacing = self.letter_spacing * max(len(line) - 1, 0)
        return advance * self.size + spacing

    @property
    def estimated_width(self):
        """Rough advance width of the widest line (no real font metrics)."""
        return max(self._line_width(line) for line in self.lines)

    @property
    def estimated_height(self):
        n = len(self.lines)
        return self.size * (1 + (n - 1) * self.line_spacing)

    def _line_x0(self, line):
        w = self._line_width(line)
        if self.align == "left":
            return self.at[0]
        if self.align == "right":
            return self.at[0] - w
        return self.at[0] - w / 2

    def bounds(self):
        """Estimated ((min...), (max...)) the finished text would occupy."""
        x0 = min(self._line_x0(line) for line in self.lines)
        x1 = max(self._line_x0(line) + self._line_width(line)
                 for line in self.lines)
        return ((x0, self.at[1] - self.depth / 2, self.at[2]),
                (x1, self.at[1] + self.depth / 2,
                 self.at[2] + self.estimated_height))

    def placeholder_mesh(self):
        """One bounding slab per line -- for blocking/framing only."""
        mesh = None
        top = self.at[2] + self.estimated_height
        for i, line in enumerate(self.lines):
            width = max(self._line_width(line), 1e-6)
            z1 = top - i * self.size * self.line_spacing
            profile = rectangle_profile(
                width, self.size,
                center=(self._line_x0(line) + width / 2, z1 - self.size / 2))
            slab = extrude_profile(profile, self.depth,
                                   at=(0, self.at[1], 0),
                                   name="text-3d-placeholder")
            mesh = slab if mesh is None else mesh.merged(slab)
        return mesh

    def mesh(self, font=None, resolution=36):
        """REAL extruded glyph mesh (text3d.TextMesh) for this spec.

        ``size`` here is cap height, so it is converted to the font's
        em size via its measured cap-height ratio; ``at``/``align``/
        spacing/bevel carry over, baseline placed so the first line
        occupies the top ``size`` of the estimated bounds.  ``font``
        overrides the spec's recorded font name (path or family).
        """
        try:
            from .text3d import load_font, text_object
        except ImportError:
            from text3d import load_font, text_object
        fnt = load_font(font or self.font)
        em = self.size / max(fnt.cap_height, 0.1)
        baseline = self.at[2] + self.estimated_height - self.size
        obj = text_object(
            self.text, size=em, depth=self.depth, font=fnt,
            align=self.align, at=(self.at[0], self.at[1], baseline),
            bevel=self.bevel, letter_spacing=self.letter_spacing,
            line_spacing=self.line_spacing / 1.2, resolution=resolution)
        return obj.mesh

    def warnings(self):
        out = ["placeholder only: glyphs are not modelled and no font is "
               "loaded; bounds are estimated, not measured"]
        if self.bevel:
            out.append("bevel is recorded in the spec but not applied to "
                       "the placeholder slab")
        if self.font:
            out.append(f"font {self.font!r} is recorded but not loaded; "
                       "widths use generic estimates")
        return out

    def to_dict(self):
        return {"kind": "text-3d", "status": self.status,
                "is_placeholder": True, "text": self.text,
                "size": self.size, "depth": self.depth, "font": self.font,
                "align": self.align, "letter_spacing": self.letter_spacing,
                "line_spacing": self.line_spacing, "bevel": self.bevel,
                "at": list(self.at),
                "estimated_width": self.estimated_width,
                "estimated_height": self.estimated_height,
                "bounds": [list(b) for b in self.bounds()]}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or data.get("kind") != "text-3d":
            raise CurveError("from_dict needs a dict from Text3DSpec.to_dict() "
                             "(kind='text-3d')")
        fields = ("text", "size", "depth", "font", "align", "letter_spacing",
                  "line_spacing", "bevel", "at")
        return cls(**{k: data[k] for k in fields if k in data})


def text_3d(text, size=1.0, depth=0.2, **kwargs):
    """Placeholder 3D-text spec: ``text_3d('ASHEN', size=2, at=(0,0,3))``.

    Returns a :class:`Text3DSpec` -- validated layout data plus a
    bounding-slab placeholder mesh.  It does not model letters.
    """
    return Text3DSpec(text=text, size=size, depth=depth, **kwargs)


def cheat_sheet():
    """One-screen summary of the easy API."""
    return (
        "curves cheat sheet (metres, Z-up; 2D curve points = ground x,y)\n"
        "  cubic_bezier(a, h1, h2, b) / quadratic_bezier(a, h, b) / bezier(pts)\n"
        "      .point(t) .tangent(t) .sample(n) .sample_evenly(n) .length()\n"
        "      .point_at_distance(d) .split(t) .bounds()\n"
        "  curve_through(waypoints, closed=False) -> smooth cubic segments\n"
        "  route(waypoints, smooth=False, closed=False) -> RouteLine\n"
        "      .length .point_at(d) .at(fraction) .direction_at(d)\n"
        "      .sample(n) .sample_spacing(m) .segments() .dashes(dash, gap)\n"
        "      .ribbon(width) .tube(radius, sides)  -> MeshData\n"
        "  extrude_profile([(x,z),...], depth, at) -> closed MeshData (Y depth)\n"
        "  sweep_profile(profile, path)  rectangle_profile(w,h) circle_profile(r)\n"
        "  MeshData: .vertices .faces .bounds() .to_dict() .to_ashen_mesh()\n"
        "  text_3d('ASHEN', size, depth, align, at) -> Text3DSpec PLACEHOLDER\n"
        "      .bounds() .placeholder_mesh() .to_dict()/.from_dict() .warnings()\n"
        "      (spec + bounding slab only -- glyphs/fonts are not modelled)\n"
    )
