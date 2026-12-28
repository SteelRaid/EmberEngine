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
        "  breadth: nurbs() hermite() resample/trim/simplify/chaikin/fillet/\n"
        "    offset_polyline curve_frames tube_along_points helix/arc\n"
        "    star/rounded_rectangle/gear profiles, profile_area/centroid\n"
        "      (spec + bounding slab only -- glyphs/fonts are not modelled)\n"
    )


# ================================================================ breadth
# Blender curve breadth: NURBS / Hermite / polyline surgery / profiles.
# All pure data, deterministic, metres Z-up like the rest of the module.

def _pts(points, what="points", need=2):
    pts = [_vec3(p, f"{what}[{i}]") for i, p in enumerate(points or ())]
    if len(pts) < need:
        raise CurveError(f"{what} needs at least {need} points, got {len(pts)}")
    return pts


def _cumlen(pts, closed=False):
    seq = list(pts) + ([pts[0]] if closed else [])
    dists = [0.0]
    for a, b in zip(seq, seq[1:]):
        dists.append(dists[-1] + _len(_sub(b, a)))
    return seq, dists


def polyline_length(points, closed=False):
    """Total length of a polyline (closed adds the last->first leg)."""
    return _cumlen(_pts(points), bool(closed))[1][-1]


def polyline_centroid(points, closed=False):
    """Length-weighted centroid (midpoint of travel, not vertex mean)."""
    seq, dists = _cumlen(_pts(points), bool(closed))
    total = dists[-1]
    if total <= 0:
        raise CurveError("polyline_centroid: all points coincide")
    acc = [0.0, 0.0, 0.0]
    for a, b in zip(seq, seq[1:]):
        w = _len(_sub(b, a)) / total
        for i in range(3):
            acc[i] += 0.5 * (a[i] + b[i]) * w
    return tuple(acc)


def resample_polyline(points, count=None, spacing=None, closed=False):
    """Evenly spaced points along a polyline: by ``count`` or ``spacing`` m.

    Open lines keep both ends; closed lines return no duplicated seam.
    """
    pts = _pts(points, need=3 if closed else 2)
    seq, dists = _cumlen(pts, bool(closed))
    total = dists[-1]
    if total <= 0:
        raise CurveError("resample_polyline: zero-length polyline")
    if (count is None) == (spacing is None):
        raise CurveError("resample_polyline needs exactly one of count= / spacing=")
    if spacing is not None:
        spacing = _num(spacing, "spacing", 0.0, strict_lo=True)
        count = max(2, int(round(total / spacing)) + (0 if closed else 1))
    count = _count(count, "count", 2)
    import bisect
    out = []
    for i in range(count):
        d = total * i / count if closed else total * i / (count - 1)
        j = min(max(bisect.bisect_right(dists, d), 1), len(seq) - 1)
        span = dists[j] - dists[j - 1] or 1.0
        f = (d - dists[j - 1]) / span
        out.append(_add(_mul(seq[j - 1], 1 - f), _mul(seq[j], f)))
    return out


def trim_polyline(points, start=0.0, end=None, closed=False):
    """Sub-polyline between arc distances ``start``..``end`` (metres).

    Blender Trim Curve (factor mode is start/end as fractions via
    ``trim_polyline(pts, f0*L, f1*L)``); vertices inside are kept.
    """
    pts = _pts(points)
    seq, dists = _cumlen(pts, bool(closed))
    total = dists[-1]
    start = _num(start, "start", 0.0)
    end = total if end is None else _num(end, "end", 0.0)
    if not (0 <= start < end <= total + 1e-9):
        raise CurveError(f"trim needs 0 <= start < end <= length {total:.4g}, "
                         f"got start={start}, end={end}")
    end = min(end, total)
    inner = [p for p, d in zip(seq, dists) if start < d < end]
    ends = resample_polyline(seq, count=2)  # validates non-degenerate
    def at(d):
        import bisect
        j = min(max(bisect.bisect_right(dists, d), 1), len(seq) - 1)
        span = dists[j] - dists[j - 1] or 1.0
        f = (d - dists[j - 1]) / span
        return _add(_mul(seq[j - 1], 1 - f), _mul(seq[j], f))
    out = [at(start)] + inner + [at(end)]
    dedup = [out[0]]
    for p in out[1:]:
        if _len(_sub(p, dedup[-1])) > 1e-12:
            dedup.append(p)
    return dedup


def simplify_polyline(points, tolerance=0.05, closed=False):
    """Douglas-Peucker simplification; deviation stays <= tolerance."""
    pts = _pts(points)
    tol = _num(tolerance, "tolerance", 0.0)
    if len(pts) <= 2 or tol == 0:
        return list(pts)
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        ab = _sub(pts[b], pts[a])
        lab = _len(ab)
        worst, wi = -1.0, None
        for i in range(a + 1, b):
            ap = _sub(pts[i], pts[a])
            d = _len(ap) if lab == 0 else _len(_cross(ab, ap)) / lab
            if d > worst:
                worst, wi = d, i
        if wi is not None and worst > tol:
            keep[wi] = True
            stack += [(a, wi), (wi, b)]
    return [p for p, k in zip(pts, keep) if k]


def chaikin_smooth(points, iterations=1, closed=False, ratio=0.25):
    """Chaikin corner-cutting; endpoints kept unless ``closed``."""
    pts = _pts(points, need=3 if closed else 2)
    iterations = _count(iterations, "iterations", 0)
    ratio = _num(ratio, "ratio", 0.0, 0.5, strict_lo=True)
    for _ in range(iterations):
        seq = pts + [pts[0]] if closed else pts
        out = [] if closed else [pts[0]]
        for a, b in zip(seq, seq[1:]):
            out.append(_add(_mul(a, 1 - ratio), _mul(b, ratio)))
            out.append(_add(_mul(a, ratio), _mul(b, 1 - ratio)))
        if not closed:
            out.append(pts[-1])
        pts = out
    return pts


def fillet_polyline(points, radius=0.5, segments=6, closed=False):
    """Round every interior corner with a quadratic arc of ``radius``.

    Radius is clamped per-corner to half the shorter adjacent leg, so
    short legs never invert.  Returns a denser polyline.
    """
    pts = _pts(points, need=3)
    radius = _num(radius, "radius", 0.0, strict_lo=True)
    segments = _count(segments, "segments", 1)
    n = len(pts)
    out = [] if closed else [pts[0]]
    rng = range(n) if closed else range(1, n - 1)
    for i in rng:
        prev, cur, nxt = pts[i - 1], pts[i], pts[(i + 1) % n]
        d1, d2 = _sub(prev, cur), _sub(nxt, cur)
        l1, l2 = _len(d1), _len(d2)
        if l1 < 1e-12 or l2 < 1e-12:
            out.append(cur); continue
        r = min(radius, 0.5 * l1, 0.5 * l2)
        a = _add(cur, _mul(d1, r / l1))
        b = _add(cur, _mul(d2, r / l2))
        arc = BezierCurve((a, cur, b)).sample(segments + 1)
        out.extend(arc if closed or i > 1 else arc)
    if not closed:
        out.append(pts[-1])
    dedup = [out[0]]
    for p in out[1:]:
        if _len(_sub(p, dedup[-1])) > 1e-12:
            dedup.append(p)
    return dedup


def offset_polyline(points, distance, closed=False):
    """Offset a ground-plane (XY) polyline sideways by ``distance`` m.

    Positive = left of travel.  Miter joins, clamped to 4x distance so
    hairpins do not spike.  Z is carried through unchanged.
    """
    pts = _pts(points, need=3 if closed else 2)
    distance = _num(distance, "distance")
    n = len(pts)
    def normal(a, b):
        d = _sub(b, a)
        l = math.hypot(d[0], d[1])
        if l < 1e-12:
            raise CurveError("offset_polyline: coincident neighbouring points")
        return (-d[1] / l, d[0] / l)
    out = []
    for i in range(n):
        if closed:
            n1 = normal(pts[i - 1], pts[i]); n2 = normal(pts[i], pts[(i + 1) % n])
        elif i == 0:
            n1 = n2 = normal(pts[0], pts[1])
        elif i == n - 1:
            n1 = n2 = normal(pts[-2], pts[-1])
        else:
            n1 = normal(pts[i - 1], pts[i]); n2 = normal(pts[i], pts[i + 1])
        mx, my = n1[0] + n2[0], n1[1] + n2[1]
        ml = math.hypot(mx, my)
        if ml < 1e-9:                      # 180-degree turn
            mx, my, ml = n2[0], n2[1], 1.0
        mx, my = mx / ml, my / ml
        denom = max(0.25, mx * n2[0] + my * n2[1])
        s = distance / denom
        out.append((pts[i][0] + mx * s, pts[i][1] + my * s, pts[i][2]))
    return out


def curve_frames(points, up=(0, 0, 1), closed=False):
    """Parallel-transport frames [(point, tangent, normal, binormal)].

    Twist-minimal (unlike Frenet), so tubes/ribbons do not flip at
    inflections -- the frame Blender's curve tilt starts from.
    """
    pts = _pts(points)
    upv = _vec3(up, "up")
    seq = pts + [pts[0]] if closed else pts
    tangents = []
    for i, p in enumerate(seq):
        a = seq[max(0, i - 1)]; b = seq[min(len(seq) - 1, i + 1)]
        tangents.append(_unit(_sub(b, a), "tangent (duplicate points?)"))
    ref = upv if abs(_dot(tangents[0], _unit(upv))) < 0.9 else (1.0, 0, 0)
    normal = _unit(_sub(ref, _mul(tangents[0], _dot(ref, tangents[0]))))
    out = []
    for p, t in zip(seq, tangents):
        normal = _sub(normal, _mul(t, _dot(normal, t)))
        if _len(normal) < 1e-9:
            normal = _unit(_cross(t, (0, 0, 1)) if abs(t[2]) < 0.9
                           else _cross(t, (1, 0, 0)))
        else:
            normal = _unit(normal)
        out.append((p, t, normal, _cross(t, normal)))
    return out


@dataclass(frozen=True)
class NurbsCurve:
    """Rational B-spline: control points + weights + degree (+ knots).

    Default knots are clamped-uniform, so the curve passes through its
    end control points like Blender's NURBS path.  ``point(t)`` t in
    [0,1]; ``sample``/``length``/``sample_evenly`` mirror BezierCurve.
    """
    control_points: tuple
    weights: tuple = ()
    degree: int = 3
    knots: tuple = ()

    def __post_init__(self):
        pts = tuple(_vec3(p, f"control point {i}")
                    for i, p in enumerate(self.control_points))
        degree = _count(self.degree, "degree", 1)
        if len(pts) <= degree:
            raise CurveError(f"NURBS degree {degree} needs > {degree} control "
                             f"points, got {len(pts)}")
        w = tuple(float(x) for x in self.weights) or (1.0,) * len(pts)
        if len(w) != len(pts) or any(not math.isfinite(x) or x <= 0 for x in w):
            raise CurveError("NURBS weights: one positive number per control point")
        knots = tuple(float(k) for k in self.knots)
        if knots:
            if len(knots) != len(pts) + degree + 1 or \
                    any(b < a for a, b in zip(knots, knots[1:])):
                raise CurveError("NURBS knots must be non-decreasing, "
                                 f"{len(pts) + degree + 1} of them")
        else:
            inner = len(pts) - degree - 1
            knots = ((0.0,) * (degree + 1)
                     + tuple((i + 1) / (inner + 1) for i in range(inner))
                     + (1.0,) * (degree + 1))
        object.__setattr__(self, "control_points", pts)
        object.__setattr__(self, "weights", w)
        object.__setattr__(self, "degree", degree)
        object.__setattr__(self, "knots", knots)

    def point(self, t):
        t = _num(t, "t", 0.0, 1.0)
        lo, hi = self.knots[self.degree], self.knots[-self.degree - 1]
        u = lo + t * (hi - lo)
        if u >= hi:
            u = math.nextafter(hi, lo)
        # de Boor on homogeneous points
        pts = [(_mul(p, w) + (w,)) for p, w in
               zip(self.control_points, self.weights)]
        k = max(self.degree, min(len(pts) - 1,
                                 next((i for i in range(len(self.knots) - 1)
                                       if self.knots[i] <= u < self.knots[i + 1]),
                                      len(pts) - 1)))
        d = [pts[k - self.degree + j] for j in range(self.degree + 1)]
        for r in range(1, self.degree + 1):
            for j in range(self.degree, r - 1, -1):
                i = k - self.degree + j
                denom = self.knots[i + self.degree - r + 1] - self.knots[i]
                a = 0.0 if denom == 0 else (u - self.knots[i]) / denom
                d[j] = tuple((1 - a) * d[j - 1][c] + a * d[j][c]
                             for c in range(4))
        x, y, z, w = d[self.degree]
        return (x / w, y / w, z / w)

    def sample(self, count=33):
        count = _count(count, "count", 2)
        return [self.point(i / (count - 1)) for i in range(count)]

    def length(self, samples=256):
        return polyline_length(self.sample(_count(samples, "samples", 2)))

    def sample_evenly(self, count=33):
        return resample_polyline(self.sample(513), count=_count(count, "count", 2))

    def bounds(self, samples=200):
        return _bounds(self.sample(_count(samples, "samples", 2)))


def nurbs(control_points, weights=None, degree=3, knots=None):
    """NURBS curve shortcut: ``nurbs(pts, weights=[1,2,1], degree=2)``."""
    return NurbsCurve(tuple(control_points), tuple(weights or ()),
                      degree, tuple(knots or ()))


def hermite(start, start_tangent, end, end_tangent):
    """Cubic Hermite segment as a BezierCurve (tangents are dP/dt)."""
    s, e = _vec3(start, "start"), _vec3(end, "end")
    ts, te = _vec3(start_tangent, "start_tangent"), _vec3(end_tangent, "end_tangent")
    return BezierCurve((s, _add(s, _mul(ts, 1 / 3)),
                        _sub(e, _mul(te, 1 / 3)), e))


def helix_points(radius=1.0, height=2.0, turns=3.0, count=97, center=(0, 0, 0),
                 phase_degrees=0.0):
    """Helix polyline (springs, spiral stairs, DNA): rises ``height``."""
    radius = _num(radius, "radius", 0.0, strict_lo=True)
    height = _num(height, "height"); turns = _num(turns, "turns")
    count = _count(count, "count", 2)
    cx, cy, cz = _vec3(center, "center")
    ph = math.radians(_num(phase_degrees, "phase_degrees"))
    return [(cx + radius * math.cos(ph + math.tau * turns * i / (count - 1)),
             cy + radius * math.sin(ph + math.tau * turns * i / (count - 1)),
             cz + height * i / (count - 1)) for i in range(count)]


def arc_points(radius=1.0, start_degrees=0.0, end_degrees=90.0, count=17,
               center=(0, 0, 0), plane="xy"):
    """Circular arc points in plane xy/xz/yz (centre + radius, degrees)."""
    radius = _num(radius, "radius", 0.0, strict_lo=True)
    count = _count(count, "count", 2)
    c = _vec3(center, "center")
    axes = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
    if plane not in axes:
        raise CurveError(f"plane must be xy/xz/yz, got {plane!r}")
    a, b = axes[plane]
    out = []
    for i in range(count):
        ang = math.radians(start_degrees + (end_degrees - start_degrees)
                           * i / (count - 1))
        p = list(c); p[a] += radius * math.cos(ang); p[b] += radius * math.sin(ang)
        out.append(tuple(p))
    return out


def lissajous_points(a=3, b=2, size=(1.0, 1.0), count=129, phase_degrees=90.0,
                     center=(0, 0, 0)):
    """Lissajous figure on the ground plane (decorative paths/rails)."""
    count = _count(count, "count", 2)
    sx, sy = float(size[0]), float(size[1])
    cx, cy, cz = _vec3(center, "center")
    ph = math.radians(_num(phase_degrees, "phase_degrees"))
    return [(cx + sx * math.sin(a * math.tau * i / (count - 1) + ph),
             cy + sy * math.sin(b * math.tau * i / (count - 1)), cz)
            for i in range(count)]


def star_profile(points=5, outer_radius=1.0, inner_radius=0.45, center=(0, 0)):
    """Star outline profile (x,z) for extrude_profile."""
    points = _count(points, "points", 3)
    ro = _num(outer_radius, "outer_radius", 0.0, strict_lo=True)
    ri = _num(inner_radius, "inner_radius", 0.0, strict_lo=True)
    cx, cz = float(center[0]), float(center[1])
    out = []
    for i in range(2 * points):
        r = ro if i % 2 == 0 else ri
        ang = math.pi / 2 + math.pi * i / points
        out.append((cx + r * math.cos(ang), cz + r * math.sin(ang)))
    return out


def rounded_rectangle_profile(width=2.0, height=1.0, radius=0.25, segments=6,
                              center=(0, 0)):
    """Rounded-rect outline (x,z), radius clamped to half the short side."""
    w = _num(width, "width", 0.0, strict_lo=True)
    h = _num(height, "height", 0.0, strict_lo=True)
    r = min(_num(radius, "radius", 0.0), w / 2, h / 2)
    segments = _count(segments, "segments", 1)
    cx, cz = float(center[0]), float(center[1])
    out = []
    for sx, sz, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        ccx, ccz = cx + sx * (w / 2 - r), cz + sz * (h / 2 - r)
        for i in range(segments + 1):
            ang = math.radians(a0 + 90 * i / segments)
            p = (ccx + r * math.cos(ang), ccz + r * math.sin(ang))
            if not out or math.dist(p, out[-1]) > 1e-12:
                out.append(p)
    if math.dist(out[0], out[-1]) <= 1e-12:
        out.pop()
    return out


def gear_profile(teeth=12, outer_radius=1.0, root_radius=0.8, center=(0, 0)):
    """Gear outline (x,z): 4 points per tooth, extrudable."""
    teeth = _count(teeth, "teeth", 3)
    ro = _num(outer_radius, "outer_radius", 0.0, strict_lo=True)
    rr = _num(root_radius, "root_radius", 0.0, strict_lo=True)
    if rr >= ro:
        raise CurveError("gear root_radius must be < outer_radius")
    cx, cz = float(center[0]), float(center[1])
    out = []
    for i in range(teeth):
        base = math.tau * i / teeth
        for frac, r in ((0.0, rr), (0.25, rr), (0.4, ro), (0.65, ro), (0.8, rr)):
            ang = base + frac * math.tau / teeth
            out.append((cx + r * math.cos(ang), cz + r * math.sin(ang)))
    return out


def profile_area(profile):
    """Signed area of an (x,z) profile (positive = CCW in x-z plane)."""
    pts = [(float(p[0]), float(p[1])) for p in profile]
    if len(pts) < 3:
        raise CurveError("profile_area needs at least 3 points")
    return 0.5 * sum(x1 * z2 - x2 * z1
                     for (x1, z1), (x2, z2) in zip(pts, pts[1:] + pts[:1]))


def profile_centroid(profile):
    """Area centroid (x,z) of a simple profile."""
    pts = [(float(p[0]), float(p[1])) for p in profile]
    a = profile_area(pts)
    if abs(a) < 1e-14:
        raise CurveError("profile_centroid: degenerate (zero-area) profile")
    cx = cz = 0.0
    for (x1, z1), (x2, z2) in zip(pts, pts[1:] + pts[:1]):
        cr = x1 * z2 - x2 * z1
        cx += (x1 + x2) * cr; cz += (z1 + z2) * cr
    return (cx / (6 * a), cz / (6 * a))


def tube_along_points(points, radius=0.1, sides=10, capped=True, name="Tube"):
    """Round tube MeshData along any polyline (parallel-transport rings)."""
    radius = _num(radius, "radius", 0.0, strict_lo=True)
    sides = _count(sides, "sides", 3)
    frames = curve_frames(points)
    verts, faces = [], []
    for p, _t, nrm, binm in frames:
        for i in range(sides):
            ang = math.tau * i / sides
            d = _add(_mul(nrm, math.cos(ang)), _mul(binm, math.sin(ang)))
            verts.append(_add(p, _mul(d, radius)))
    for r in range(len(frames) - 1):
        for i in range(sides):
            j = (i + 1) % sides
            a, b = r * sides + i, r * sides + j
            c, d = (r + 1) * sides + j, (r + 1) * sides + i
            faces += [(a, c, b), (a, d, c)]
    if capped:
        for ring, flip in ((0, True), (len(frames) - 1, False)):
            ci = len(verts); verts.append(frames[ring][0])
            for i in range(sides):
                j = (i + 1) % sides
                a, b = ring * sides + i, ring * sides + j
                faces.append((ci, b, a) if flip else (ci, a, b))
    return MeshData(tuple(verts), tuple(faces), name)


def breadth_selftest():
    """Embedded proof: every breadth op above, checked numerically."""
    checks = []
    def ok(name, cond):
        checks.append(name)
        if not cond:
            raise CurveError(f"breadth_selftest failed: {name}")
    line = [(0, 0, 0), (3, 0, 0), (3, 4, 0)]
    ok("length", polyline_length(line) == 7.0)
    ok("centroid", abs(polyline_centroid(line)[0] - (3 * 1.5 + 4 * 3) / 7) < 1e-9)
    rs = resample_polyline(line, spacing=1.0)
    ok("resample", len(rs) == 8 and rs[-1] == (3.0, 4.0, 0.0))
    ok("trim", polyline_length(trim_polyline(line, 2, 5)) == 3.0)
    ok("simplify", len(simplify_polyline(
        [(i, 0.01 * (i % 2), 0) for i in range(11)], 0.05)) == 2)
    ok("chaikin", len(chaikin_smooth(line, 2)) == 12)
    fil = fillet_polyline(line, radius=1.0, segments=8)
    ok("fillet", polyline_length(fil) < 7.0 and len(fil) > 3)
    off = offset_polyline([(0, 0, 0), (10, 0, 0)], 2.0)
    ok("offset", all(abs(p[1] - 2.0) < 1e-9 for p in off))
    fr = curve_frames(helix_points(count=25))
    ok("frames", all(abs(_len(n) - 1) < 1e-9 and abs(_dot(t, n)) < 1e-9
                     for _p, t, n, _b in fr))
    nc = nurbs([(0, 0, 0), (1, 2, 0), (3, 2, 0), (4, 0, 0)])
    ok("nurbs_ends", nc.point(0) == (0.0, 0.0, 0.0)
       and math.dist(nc.point(1), (4, 0, 0)) < 1e-9 and nc.length() > 4)
    circ = nurbs([(1, 0, 0), (1, 1, 0), (0, 1, 0)],
                 weights=[1, 0.70710678, 1], degree=2)
    ok("nurbs_circle", all(abs(math.hypot(p[0], p[1]) - 1) < 1e-6
                           for p in circ.sample(33)))
    ok("hermite", hermite((0, 0, 0), (3, 0, 0), (1, 1, 0), (0, 3, 0)).point(0.5)[0] > 0)
    ok("helix", helix_points(height=2, turns=1, count=5)[-1][2] == 2.0)
    ok("arc", math.dist(arc_points(radius=2, end_degrees=90)[-1], (0, 2, 0)) < 1e-9)
    ok("lissajous", len(lissajous_points(count=17)) == 17)
    ok("star", len(star_profile(5)) == 10 and profile_area(star_profile(5)) > 0)
    rr = rounded_rectangle_profile(2, 1, 0.25)
    ok("rounded_rect", 1.7 < abs(profile_area(rr)) < 2.0)
    ok("gear", len(gear_profile(8)) == 40)
    ok("centroid_profile",
       math.dist(profile_centroid(rectangle_profile(2, 2)), (0, 1)) < 1e-9)
    tube = tube_along_points(helix_points(count=13), radius=0.1, sides=8)
    ok("tube", tube.face_count == 12 * 8 * 2 + 16 and tube.signed_volume() != 0)
    try:
        nurbs([(0, 0, 0), (1, 1, 0)], degree=3); ok("nurbs_error", False)
    except CurveError:
        ok("nurbs_error", True)
    return {"module": "curves", "checks": len(checks), "passed": checks}


__all__ += ["NurbsCurve", "nurbs", "hermite", "polyline_length",
            "polyline_centroid", "resample_polyline", "trim_polyline",
            "simplify_polyline", "chaikin_smooth", "fillet_polyline",
            "offset_polyline", "curve_frames", "helix_points", "arc_points",
            "lissajous_points", "star_profile", "rounded_rectangle_profile",
            "gear_profile", "profile_area", "profile_centroid",
            "tube_along_points", "breadth_selftest"]


# --------------------------------------------------------------------------
# Wave26: Blender curve bevel profile + curve resolution (resolution_u).
# Blender semantics as data: a curve's bevel is a cross-section profile
# swept along the resolved curve; resolution_u is segments per spline
# segment, so raising it subdivides the path (more rings), while
# bevel_resolution subdivides the profile (more sides per ring).
# --------------------------------------------------------------------------

_BEVEL_SHAPES = ("round", "square", "diamond")


def bevel_profile(radius=0.1, resolution=4, shape="round"):
    """Cross-section profile for a beveled curve (Blender bevel depth /
    bevel resolution), as ``(side, up)`` points for :func:`sweep_profile`.

    ``radius`` is Blender's bevel depth (half-width of the section).
    ``shape="round"``: regular polygon with ``4 * resolution`` sides
    (resolution 1 = diamond-section tube, 4 = 16-gon, ...), vertices on
    the circle of ``radius``. ``"square"``: the 4 corners at
    ``(+-radius, +-radius)`` (resolution ignored -- a square section has
    no curve to subdivide). ``"diamond"``: 4 points on the axes.
    A custom profile (list of ``(x, z)`` points) may be passed as
    ``shape`` instead; it is validated/normalised like any profile.
    """
    radius = _num(radius, "bevel radius (depth)", 0.0, strict_lo=True)
    resolution = _count(resolution, "bevel resolution", 1)
    if isinstance(shape, (list, tuple)):
        return _clean_profile(shape)
    if shape not in _BEVEL_SHAPES:
        raise CurveError(
            f"bevel shape must be one of {_BEVEL_SHAPES} or a custom "
            f"[(x, z), ...] profile, got {shape!r}")
    if shape == "square":
        return rectangle_profile(2 * radius, 2 * radius, center=(0.0, 0.0))
    if shape == "diamond":
        return [(radius, 0.0), (0.0, radius), (-radius, 0.0),
                (0.0, -radius)]
    return circle_profile(radius, sides=4 * resolution)


def _resolution_count(value, name="resolution_u"):
    if isinstance(value, bool) or int(value) != value or value < 1:
        raise CurveError(
            f"{name} must be an int >= 1 (segments per spline segment; "
            f"Blender default 12), got {value!r}")
    return int(value)


def sample_at_resolution(source, resolution_u=12):
    """Resolve a curve to points at Blender ``resolution_u``: that many
    segments *per spline segment*, endpoints included exactly.

    ``source`` may be a :class:`BezierCurve` / :class:`NurbsCurve`
    (one segment -> ``resolution_u + 1`` points), a list of Bezier
    segments as from :func:`curve_through` (legs share endpoints, no
    duplicates), a :class:`RouteLine` (its waypoints are treated as a
    curve through points, honouring ``closed``), or a plain point list
    (curve through those waypoints). Resolution 1 gives the bare
    segment endpoints -- the coarse cage; higher values converge on
    the true curve (length is monotonic from below for a convex arc).
    """
    res = _resolution_count(resolution_u)
    if isinstance(source, (BezierCurve, NurbsCurve)):
        return source.sample(res + 1)
    if isinstance(source, RouteLine):
        segments = curve_through(list(source.points),
                                 closed=source.closed)
    elif isinstance(source, (list, tuple)) and source and \
            isinstance(source[0], BezierCurve):
        segments = list(source)
    elif isinstance(source, (list, tuple)):
        segments = curve_through([_vec3(p, f"waypoint {i}")
                                  for i, p in enumerate(source)])
    else:
        raise CurveError(
            "sample_at_resolution needs a BezierCurve, NurbsCurve, "
            f"RouteLine, segment list or point list, got {source!r}")
    points = []
    for segment in segments:
        leg = segment.sample(res + 1)
        points.extend(leg[1:] if points else leg)
    return points


def curve_mesh(source, resolution_u=12, bevel_depth=0.1,
               bevel_resolution=4, bevel_shape="round", capped=True,
               name="curve-mesh"):
    """Curve -> tube MeshData: resolve at ``resolution_u``, then sweep
    the bevel profile (``bevel_depth`` / ``bevel_resolution`` /
    ``bevel_shape``, see :func:`bevel_profile`) along it.

    Ring count is ``len(sample_at_resolution(source, resolution_u))``
    and each ring has ``len(bevel_profile(...))`` vertices, so the two
    resolutions control path smoothness and section smoothness
    independently, exactly as in Blender. ``bevel_depth=0`` is refused
    (a zero-depth bevel is a line, not a mesh -- use ``RouteLine``
    dashes/ribbon for that)."""
    depth = _num(bevel_depth, "bevel_depth", 0.0, strict_lo=True)
    profile = bevel_profile(depth, bevel_resolution, bevel_shape)
    points = sample_at_resolution(source, resolution_u)
    return sweep_profile(profile, points, capped=capped, name=name)


__all__ += ["bevel_profile", "sample_at_resolution", "curve_mesh"]
