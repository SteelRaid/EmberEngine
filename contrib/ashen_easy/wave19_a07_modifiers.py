"""Wave19 A07: curves + text + bevel + deform + shrinkwrap modifiers.

The Blender modifier stack pieces ashen_easy did not have yet, as plain
functions over ``scene_graph.IndexedMesh`` (Z-up, metres, never mutate
inputs, material slots / UVs carried where topology survives)::

    from ashen_easy.wave19_a07_modifiers import (
        bevel, simple_deform, lattice_deform, curve_deform, wave_deform,
        shrinkwrap, distance_to_mesh, nurbs_curve, curve_bevel_mesh,
        text_on_curve, to_indexed)
    from ashen_easy.scene_graph import box_mesh, cylinder_mesh, sphere_mesh

    plinth = bevel(box_mesh("Plinth", size=(4, 2, 0.5)), width=0.08,
                   segments=4)                       # round edge bevel
    column = simple_deform(cylinder_mesh(radius=0.4, height=3, sides=48),
                           "twist", angle_deg=180)   # bend/twist/taper/stretch
    drape  = shrinkwrap(grid, sphere_mesh(radius=1), offset=0.02)
    swoosh = curve_bevel_mesh(nurbs_curve([(-3, 0, 0), (0, 1, 2), (3, 0, 0)]),
                              radius=0.09, taper=(1.0, 0.25), twist_deg=90)
    title  = text_on_curve("ASHEN", arc_points, size=1.2, depth=0.3,
                           bevel=0.03)               # real glyphs, bent

Honest limits: ``bevel`` is a real edge-bevel for closed manifold
polygon meshes (quads/ngons; angle threshold picks the edges, profile
is an exact arc around each edge line, corner patches fan to a raised
centre).  It is not Blender's full bevel: no per-edge weights, no
custom profile curve, no miter/spread modes, and triangulated
coplanar faces (raw text glyphs) should use text3d's own glyph bevel
instead.  Width must leave every inset face positive -- too-wide
widths raise with the fix instead of self-intersecting silently.
``shrinkwrap`` nearest-surface is exact point-to-triangle (numpy,
chunked); project mode is exact ray-to-triangle.  Deforms are exact
per-vertex maps with optional vertex weights and limits, like
Blender's Simple Deform / Lattice / Curve / Wave modifiers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .mesh_ops import weld
from .scene_graph import IndexedMesh

__all__ = [
    "ModifierError", "bevel", "simple_deform", "lattice_deform",
    "curve_deform", "wave_deform", "shrinkwrap", "distance_to_mesh",
    "NurbsCurve", "nurbs_curve", "curve_bevel_mesh", "text_on_curve",
    "to_indexed", "to_mesh_data", "cheat_sheet",
    "DEFORM_MODES", "SHRINKWRAP_MODES",
]

DEFORM_MODES = ("bend", "twist", "taper", "stretch")
SHRINKWRAP_MODES = ("nearest_surface", "nearest_vertex", "project")
_AXES = {"x": 0, "y": 1, "z": 2}


class ModifierError(ValueError):
    """A modifier mistake with the fix written into the message."""


# ------------------------------------------------------------------ helpers
def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])
def _len(a): return math.sqrt(_dot(a, a))


def _unit(a, what="direction"):
    n = _len(a)
    if n < 1e-12:
        raise ModifierError(f"{what} has no direction (zero length); "
                            "move the points apart")
    return _mul(a, 1.0 / n)


def _num(value, name, lo=None, hi=None, strict_lo=False):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ModifierError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(value):
        raise ModifierError(f"{name} must be finite, got {value!r}")
    if lo is not None and (value <= lo if strict_lo else value < lo):
        raise ModifierError(f"{name} must be {'>' if strict_lo else '>='} {lo}, got {value}")
    if hi is not None and value > hi:
        raise ModifierError(f"{name} must be <= {hi}, got {value}")
    return value


def _count(value, name, lo):
    if isinstance(value, bool) or int(value) != value:
        raise ModifierError(f"{name} must be a whole number >= {lo}, got {value!r}")
    value = int(value)
    if value < lo:
        raise ModifierError(f"{name} must be >= {lo}, got {value}")
    return value


def _vec3(value, name="point"):
    try:
        parts = [float(v) for v in value]
    except (TypeError, ValueError) as exc:
        raise ModifierError(f"{name} must be (x, y, z) numbers, got {value!r}") from exc
    if len(parts) == 2:
        parts.append(0.0)
    if len(parts) != 3 or not all(math.isfinite(v) for v in parts):
        raise ModifierError(f"{name} must be (x, y, z) finite numbers, got {value!r}")
    return tuple(parts)


def _axis(value, name="axis"):
    if isinstance(value, str) and value.lower() in _AXES:
        return _AXES[value.lower()]
    if value in (0, 1, 2):
        return int(value)
    raise ModifierError(f"{name} must be 'x', 'y' or 'z', got {value!r}")


def _check(mesh, what="mesh"):
    if not isinstance(mesh, IndexedMesh):
        raise ModifierError(
            f"{what} must be a scene_graph.IndexedMesh, got {mesh!r}. "
            "Convert first: to_indexed(mesh_data_or_text_mesh), or build "
            "with box_mesh()/cylinder_mesh()/sphere_mesh().")
    return mesh


def to_indexed(obj, name=None):
    """IndexedMesh from IndexedMesh / curves.MeshData / text3d.TextMesh /
    (vertices, faces).  Triangle faces stay triangles."""
    if isinstance(obj, IndexedMesh):
        return obj.copy(name) if name else obj
    verts = getattr(obj, "vertices", None)
    faces = getattr(obj, "faces", None)
    if verts is None and isinstance(obj, (tuple, list)) and len(obj) == 2:
        verts, faces = obj
    if verts is None or faces is None:
        raise ModifierError(f"to_indexed needs a mesh with vertices/faces, got {obj!r}")
    return IndexedMesh(name or getattr(obj, "name", "") or "mesh",
                       [_vec3(v, "vertex") for v in verts],
                       [tuple(int(i) for i in f) for f in faces])


def to_mesh_data(mesh):
    """curves.MeshData (triangulated) from an IndexedMesh."""
    from .curves import MeshData
    _check(mesh)
    tris = tuple(tri for _fi, tri in mesh.triangulate())
    return MeshData(tuple(mesh.vertices), tris, mesh.name)


def _rebuild(mesh, vertices, name=None):
    """Same topology/materials/UVs/attributes, new vertex positions."""
    return IndexedMesh(
        name or mesh.name, list(vertices), list(mesh.faces),
        uv_layers={k: list(v) for k, v in mesh.uv_layers.items()},
        face_materials=list(mesh.face_materials),
        material_slots=[s.copy() for s in mesh.material_slots],
        attributes={d: dict(a) for d, a in mesh.attributes.items()})


def _weights(weights, count):
    if weights is None:
        return [1.0] * count
    w = [_num(v, "vertex weight", 0.0, 1.0) for v in weights]
    if len(w) != count:
        raise ModifierError(f"weights has {len(w)} entries, mesh has "
                            f"{count} vertices; one weight per vertex")
    return w


def _map_vertices(mesh, fn, weights=None, name=None):
    _check(mesh)
    w = _weights(weights, len(mesh.vertices))
    out = []
    for v, wi in zip(mesh.vertices, w):
        moved = fn(v)
        out.append(v if wi == 0.0 else moved if wi == 1.0 else
                   tuple(v[i] + (moved[i] - v[i]) * wi for i in range(3)))
    return _rebuild(mesh, out, name)


def _bounds(mesh):
    lo = tuple(min(v[i] for v in mesh.vertices) for i in range(3))
    hi = tuple(max(v[i] for v in mesh.vertices) for i in range(3))
    return lo, hi


def _limits(limits):
    try:
        a, b = float(limits[0]), float(limits[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise ModifierError(f"limits must be (low, high) in 0..1, got {limits!r}") from exc
    if not (0.0 <= a < b <= 1.0):
        raise ModifierError(f"limits must satisfy 0 <= low < high <= 1, got {limits!r}")
    return a, b


def _t_of(value, lo, hi, limits):
    """Normalised position along an axis, clamped/remapped by limits."""
    t = 0.0 if hi - lo < 1e-12 else (value - lo) / (hi - lo)
    a, b = limits
    return min(1.0, max(0.0, (t - a) / (b - a)))


# ------------------------------------------------------------------- bevel
def bevel(mesh, width=0.05, segments=2, angle_deg=30.0, profile="round",
          name=None):
    """Bevel modifier: round/chamfer the sharp edges of a closed mesh.

    Edges whose face-normal angle exceeds ``angle_deg`` are bevelled
    (``angle_deg=0`` bevels every edge).  ``segments=1`` is a flat
    chamfer; more segments follow the exact arc of radius ``width``
    around each edge line (``profile="flat"`` lerps instead).  Corner
    patches fan to a centre raised toward the original vertex.
    Material slots: inset faces keep their slot, bevel strips take the
    first face's slot, corner patches slot 0.  UVs are dropped (the
    topology changes); re-project with the UV tools if needed.
    """
    _check(mesh)
    width = _num(width, "bevel width", 0.0, strict_lo=True)
    segments = _count(segments, "bevel segments", 1)
    angle_deg = _num(angle_deg, "angle_deg", 0.0, 180.0)
    if profile not in ("round", "flat"):
        raise ModifierError(f"profile must be 'round' or 'flat', got {profile!r}")
    m = weld(mesh)
    normals = [m.face_normal(fi) for fi in range(len(m.faces))]

    # edge census: (a, b) -> [(face, a, b) in face traversal order]
    edges = {}
    for fi, face in enumerate(m.faces):
        for k, a in enumerate(face):
            b = face[(k + 1) % len(face)]
            edges.setdefault((min(a, b), max(a, b)), []).append((fi, a, b))
    bad = [e for e, occ in edges.items() if len(occ) != 2]
    if bad:
        raise ModifierError(
            f"bevel needs a closed manifold mesh; {len(bad)} edges are "
            f"open or non-manifold (e.g. {bad[0]}). Fix: close the mesh "
            "or weld duplicate vertices first.")
    cos_limit = math.cos(math.radians(angle_deg))
    selected = {}
    for e, ((f1, _a, _b), (f2, _c, _d)) in edges.items():
        if _dot(normals[f1], normals[f2]) < cos_limit - 1e-12:
            selected[e] = (f1, f2)
    if not selected:
        raise ModifierError(
            f"no edges sharper than angle_deg={angle_deg:g}; lower "
            "angle_deg (0 bevels every edge) or check the mesh is not "
            "already smooth/round.")

    # inset corner per (face, corner): offset selected edges inward
    pool, pool_index = [], {}

    def vid(p):
        key = tuple(round(c, 9) for c in p)
        if key not in pool_index:
            pool_index[key] = len(pool)
            pool.append(p)
        return pool_index[key]

    inset = {}          # (face, vertex) -> pool index
    inset_faces = []
    for fi, face in enumerate(m.faces):
        n = normals[fi]
        pts = []
        for k, v in enumerate(face):
            prev_v, next_v = face[k - 1], face[(k + 1) % len(face)]
            w_prev = width if (min(prev_v, v), max(prev_v, v)) in selected else 0.0
            w_next = width if (min(v, next_v), max(v, next_v)) in selected else 0.0
            p = m.vertices[v]
            if w_prev or w_next:
                d_prev = _unit(_sub(p, m.vertices[prev_v]), "face edge")
                d_next = _unit(_sub(m.vertices[next_v], p), "face edge")
                in_prev = _cross(n, d_prev)     # interior side of prev edge
                in_next = _cross(n, d_next)
                # solve dot(x-p, in_prev)=w_prev, dot(x-p, in_next)=w_next
                # in the face plane basis (in_prev, cross(n, in_prev))
                e2 = _cross(n, in_prev)
                a11, a12 = 1.0, 0.0
                a21, a22 = _dot(in_next, in_prev), _dot(in_next, e2)
                if abs(a22) < 1e-9:
                    raise ModifierError(
                        "bevel hit a 180-degree face corner; simplify "
                        "the polygon (remove collinear vertices) first.")
                y = (w_next - a21 * w_prev) / a22
                p = _add(p, _add(_mul(in_prev, w_prev), _mul(e2, y)))
            pts.append(p)
            inset[(fi, v)] = vid(p)
        # inset polygon must stay positive-area and same-facing
        nx = ny = nz = 0.0
        for k, p in enumerate(pts):
            q = pts[(k + 1) % len(pts)]
            nx += (p[1] - q[1]) * (p[2] + q[2])
            ny += (p[2] - q[2]) * (p[0] + q[0])
            nz += (p[0] - q[0]) * (p[1] + q[1])
        crossed = any(
            _dot(_sub(pts[(k + 1) % len(pts)], pts[k]),
                 _sub(m.vertices[face[(k + 1) % len(face)]],
                      m.vertices[face[k]])) <= 1e-12
            for k in range(len(face)))
        if crossed or _dot((nx, ny, nz), n) <= 1e-12:
            raise ModifierError(
                f"bevel width {width:g} is too wide for face {fi} "
                f"({len(face)} corners); the inset face collapses. "
                f"Fix: width below half the narrowest face, e.g. "
                f"{width / 2:g}.")
        inset_faces.append(tuple(inset[(fi, v)] for v in face))

    faces_out, mats_out = [], []

    def add_face(idxs, slot):
        cleaned = []
        for i in idxs:
            if not cleaned or cleaned[-1] != i:
                cleaned.append(i)
        if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
            cleaned.pop()
        if len(set(cleaned)) >= 3:
            faces_out.append(tuple(cleaned))
            mats_out.append(slot)

    for fi, face in enumerate(inset_faces):
        add_face(face, m.face_materials[fi])

    # bevel strips + corner ring segments
    corner_segments = {}    # vertex -> [directed point-index lists]
    for (a, b), (f1, f2) in selected.items():
        # f1 traversal of this edge, f2 traversal (opposite)
        occ = edges[(a, b)]
        (fa, a1, b1), (fb, a2, b2) = occ[0], occ[1]
        assert (a1, b1) == (b2, a2)
        edge_dir = _unit(_sub(m.vertices[b1], m.vertices[a1]), "bevel edge")
        rows = []
        for s_i in range(segments + 1):
            s = s_i / segments
            row = []
            # same physical endpoint on both faces (fb traverses b1->a1)
            for end_f, end_g in ((a1, a1), (b1, b1)):
                pf, pg = pool[inset[(fa, end_f)]], pool[inset[(fb, end_g)]]
                if s_i == 0:
                    row.append(inset[(fa, end_f)])
                elif s_i == segments:
                    row.append(inset[(fb, end_g)])
                elif profile == "flat":
                    row.append(vid(tuple(pf[i] + (pg[i] - pf[i]) * s
                                         for i in range(3))))
                else:
                    # exact arc: slerp the radius-width offsets about
                    # the edge line, sliding the projection along it
                    def proj(p):
                        t = _dot(_sub(p, m.vertices[a1]), edge_dir)
                        return _add(m.vertices[a1], _mul(edge_dir, t))
                    pr_f, pr_g = proj(pf), proj(pg)
                    u, v = _sub(pf, pr_f), _sub(pg, pr_g)
                    # arc tangent to both faces: centre offset u+v
                    # (inside the material), radius vectors -v -> -u
                    ru, rv = _mul(v, -1.0), _mul(u, -1.0)
                    ang = math.acos(max(-1.0, min(1.0,
                                        _dot(_unit(ru), _unit(rv)))))
                    if ang < 1e-9:
                        off = u
                    else:
                        off = _add(_add(u, v),
                                   _mul(_add(_mul(ru, math.sin((1 - s) * ang)),
                                             _mul(rv, math.sin(s * ang))),
                                        1.0 / math.sin(ang)))
                    base = tuple(pr_f[i] + (pr_g[i] - pr_f[i]) * s
                                 for i in range(3))
                    row.append(vid(_add(base, off)))
            rows.append(row)            # row = [at a1 end, at b1 end]
        for s_i in range(segments):
            # boundary must oppose both inset faces (see module notes):
            # (b_f, a_f, a_g, b_g) generalised per profile step
            add_face((rows[s_i][1], rows[s_i][0],
                      rows[s_i + 1][0], rows[s_i + 1][1]),
                     m.face_materials[fa])
        # corner ring segments oppose the strip boundary: the strip
        # runs f->g at the a-end and g->f at the b-end, so the ring
        # runs g->f at a and f->g at b
        corner_segments.setdefault(a1, []).append(
            [rows[s_i][0] for s_i in range(segments, -1, -1)])
        corner_segments.setdefault(b1, []).append(
            [rows[s_i][1] for s_i in range(segments + 1)])

    # corner patches: chain the directed segments into a ring, fan it
    for v, segs in corner_segments.items():
        ring = None
        remaining = [list(s) for s in segs]
        chain = remaining.pop(0)
        while remaining:
            nxt = [s for s in remaining if s[0] == chain[-1]]
            if not nxt:
                break
            chain.extend(nxt[0][1:])
            remaining.remove(nxt[0])
        if not remaining and chain[0] == chain[-1] and len(chain) >= 4:
            ring = chain[:-1]
        else:
            # fallback (unselected edges meet here): angular order
            # around the average face normal at this vertex
            pts_idx = []
            for s in segs:
                for i in s:
                    if i not in pts_idx:
                        pts_idx.append(i)
            if len(pts_idx) < 3:
                continue
            centre = tuple(sum(pool[i][k] for i in pts_idx) / len(pts_idx)
                           for k in range(3))
            n_avg = _unit(tuple(
                sum(normals[fi][k] for fi, face in enumerate(m.faces)
                    if v in face) for k in range(3)), "vertex normal")
            ref = _unit(_sub(pool[pts_idx[0]], centre), "corner ring")
            side = _cross(n_avg, ref)
            ring = sorted(pts_idx, key=lambda i: math.atan2(
                _dot(_sub(pool[i], centre), side),
                _dot(_sub(pool[i], centre), ref)))
            # orient so the fan faces outward (toward the old vertex)
            test = _cross(_sub(pool[ring[1]], pool[ring[0]]),
                          _sub(pool[ring[2]], pool[ring[0]]))
            if _dot(test, _sub(m.vertices[v], centre)) < 0:
                ring.reverse()
        if ring is None or len(ring) < 3:
            continue
        if segments == 1 and len(ring) == 3:
            add_face(tuple(ring), 0)
            continue
        centre = tuple(sum(pool[i][k] for i in ring) / len(ring)
                       for k in range(3))
        lift = 0.5 if segments > 1 else 0.0
        q = vid(tuple(centre[k] + (m.vertices[v][k] - centre[k]) * lift
                      for k in range(3)))
        for k in range(len(ring)):
            add_face((ring[k], ring[(k + 1) % len(ring)], q), 0)

    return IndexedMesh(name or f"{mesh.name}-bevel", pool, faces_out,
                       face_materials=mats_out,
                       material_slots=[s.copy() for s in m.material_slots])


# ------------------------------------------------------------------ deform
def simple_deform(mesh, mode="bend", angle_deg=90.0, factor=0.5,
                  axis="z", bend_axis=None, origin=None, limits=(0.0, 1.0),
                  taper_curve=None, weights=None, name=None):
    """Blender Simple Deform: bend / twist / taper / stretch.

    ``axis`` is the deform axis (the mesh's length).  Bend curls the
    length toward ``bend_axis`` (default: the first transverse axis)
    by ``angle_deg`` over the full length; twist rotates around
    ``axis`` by ``angle_deg``; taper scales the transverse axes by
    ``1 + factor*t`` (or ``taper_curve(t)``); stretch scales the
    length by ``1 + factor*t`` with volume-preserving transverse
    shrink.  ``t`` runs 0..1 along the axis, remapped by ``limits``.
    ``origin`` defaults to the bounds centre (bend/twist pivot).
    """
    _check(mesh)
    if mode not in DEFORM_MODES:
        raise ModifierError(f"mode must be one of {DEFORM_MODES}, got {mode!r}")
    ax = _axis(axis)
    others = [i for i in range(3) if i != ax]
    bend_ax = _axis(bend_axis, "bend_axis") if bend_axis is not None else others[0]
    if bend_ax == ax:
        raise ModifierError("bend_axis must differ from axis")
    angle = math.radians(_num(angle_deg, "angle_deg"))
    factor = _num(factor, "factor")
    limits = _limits(limits)
    lo, hi = _bounds(mesh)
    org = _vec3(origin, "origin") if origin is not None else \
        tuple((lo[i] + hi[i]) / 2 for i in range(3))
    length = hi[ax] - lo[ax]
    if length < 1e-12:
        raise ModifierError(f"mesh has no extent along axis {axis!r}; "
                            "pick the axis the mesh is long in")
    if mode == "bend" and abs(angle) < 1e-9:
        raise ModifierError("bend angle_deg must be non-zero")
    if mode == "stretch" and factor <= -1.0:
        raise ModifierError("stretch factor must be > -1 (length stays positive)")

    def fn(v):
        t = _t_of(v[ax], lo[ax], hi[ax], limits)
        out = list(v)
        if mode == "twist":
            a = angle * t
            ca, sa = math.cos(a), math.sin(a)
            i, j = others
            di, dj = v[i] - org[i], v[j] - org[j]
            out[i] = org[i] + di * ca - dj * sa
            out[j] = org[j] + di * sa + dj * ca
        elif mode == "bend":
            # radius from total angle over the limited length span
            span = length * (limits[1] - limits[0])
            radius = span / angle
            phi = angle * t
            u = v[ax] - lo[ax] - limits[0] * length   # along length
            w = v[bend_ax] - org[bend_ax]             # transverse offset
            # point on the curl: angle phi, radius (radius + w); the
            # unbent part (t clamped) keeps its extra length straight
            base_u = min(max(u, 0.0), span)
            extra = u - base_u
            out[ax] = lo[ax] + limits[0] * length + \
                (radius + w) * math.sin(phi) + extra * math.cos(phi)
            out[bend_ax] = org[bend_ax] + (radius + w) * math.cos(phi) \
                - radius - extra * math.sin(phi)
        elif mode == "taper":
            s = taper_curve(t) if taper_curve is not None else 1.0 + factor * t
            s = _num(s, "taper scale")
            for i in others:
                out[i] = org[i] + (v[i] - org[i]) * s
        elif mode == "stretch":
            s = 1.0 + factor * t
            out[ax] = lo[ax] + (v[ax] - lo[ax]) * s
            inv = 1.0 / math.sqrt(s)
            for i in others:
                out[i] = org[i] + (v[i] - org[i]) * inv
        return tuple(out)

    return _map_vertices(mesh, fn, weights, name or f"{mesh.name}-{mode}")


def lattice_deform(mesh, resolution=(2, 2, 2), offsets=None, bounds=None,
                   weights=None, name=None):
    """Lattice (FFD) deform: trilinear cage over the mesh bounds.

    ``resolution`` is cage points per axis (>=2).  ``offsets`` is a
    dict {(i, j, k): (dx, dy, dz)} or a callable (u, v, w) -> offset
    sampled at each cage point (u, v, w in 0..1).  Vertices outside
    ``bounds`` (default mesh bounds) clamp to the cage surface.
    """
    _check(mesh)
    try:
        res = tuple(_count(r, "lattice resolution", 2) for r in resolution)
    except TypeError as exc:
        raise ModifierError(f"resolution must be (nx, ny, nz), got {resolution!r}") from exc
    if len(res) != 3:
        raise ModifierError(f"resolution must be (nx, ny, nz), got {resolution!r}")
    lo, hi = bounds if bounds is not None else _bounds(mesh)
    lo, hi = _vec3(lo, "bounds low"), _vec3(hi, "bounds high")
    if any(hi[i] - lo[i] < 1e-12 for i in range(3)):
        raise ModifierError("lattice bounds need extent on every axis; "
                            "pass bounds= for a flat mesh")
    cage = {}
    for i in range(res[0]):
        for j in range(res[1]):
            for k in range(res[2]):
                u, v, w = i / (res[0] - 1), j / (res[1] - 1), k / (res[2] - 1)
                if offsets is None:
                    off = (0.0, 0.0, 0.0)
                elif callable(offsets):
                    off = _vec3(offsets(u, v, w), "lattice offset")
                else:
                    off = _vec3(offsets.get((i, j, k), (0, 0, 0)),
                                "lattice offset")
                cage[(i, j, k)] = off

    def fn(p):
        uvw = [min(1.0, max(0.0, (p[i] - lo[i]) / (hi[i] - lo[i])))
               for i in range(3)]
        cell, frac = [], []
        for i in range(3):
            g = uvw[i] * (res[i] - 1)
            c = min(int(g), res[i] - 2)
            cell.append(c)
            frac.append(g - c)
        off = [0.0, 0.0, 0.0]
        for di in (0, 1):
            for dj in (0, 1):
                for dk in (0, 1):
                    wgt = ((frac[0] if di else 1 - frac[0]) *
                           (frac[1] if dj else 1 - frac[1]) *
                           (frac[2] if dk else 1 - frac[2]))
                    o = cage[(cell[0] + di, cell[1] + dj, cell[2] + dk)]
                    for i in range(3):
                        off[i] += o[i] * wgt
        return tuple(p[i] + off[i] for i in range(3))

    return _map_vertices(mesh, fn, weights, name or f"{mesh.name}-lattice")


def _curve_points(curve, samples=256, up=(0.0, 0.0, 1.0)):
    """Evenly spaced points + parallel-transport frames along a curve.

    Accepts NurbsCurve, curves.BezierCurve, or a point list (polyline,
    arc-length resampled).  Returns (points, tangents, normals,
    binormals, total_length) with len == samples + 1.
    """
    if hasattr(curve, "sample_evenly"):
        pts = [tuple(p) for p in curve.sample_evenly(samples + 1)]
    elif hasattr(curve, "sample"):
        pts = [tuple(p) for p in curve.sample(samples + 1)]
    else:
        raw = [_vec3(p, "curve point") for p in curve]
        if len(raw) < 2:
            raise ModifierError("curve needs at least 2 points")
        seg = [_len(_sub(raw[i + 1], raw[i])) for i in range(len(raw) - 1)]
        total = sum(seg)
        if total < 1e-12:
            raise ModifierError("curve has zero length; spread the points")
        pts, acc, idx = [], 0.0, 0
        for s in range(samples + 1):
            d = total * s / samples
            while idx < len(seg) - 1 and acc + seg[idx] < d:
                acc += seg[idx]
                idx += 1
            f = 0.0 if seg[idx] < 1e-12 else (d - acc) / seg[idx]
            pts.append(tuple(raw[idx][i] + (raw[idx + 1][i] - raw[idx][i]) * f
                             for i in range(3)))
    tangents = []
    for i, p in enumerate(pts):
        a = pts[max(i - 1, 0)]
        b = pts[min(i + 1, len(pts) - 1)]
        tangents.append(_unit(_sub(b, a), "curve tangent"))
    # parallel transport; binormal starts as close to `up` as possible
    # (so text on an x-running curve stands upright: normal ~ +y,
    # binormal ~ +z), then rotates minimally along the curve
    t0 = tangents[0]
    up = _unit(_vec3(up, "up"), "up")
    seed = _cross(up, t0)
    if _len(seed) < 1e-6:
        seed = _cross((1.0, 0.0, 0.0), t0)
    normal = _unit(seed, "curve normal")
    normals, binormals = [], []
    for t in tangents:
        normal = _unit(_sub(normal, _mul(t, _dot(normal, t))), "curve normal")
        normals.append(normal)
        binormals.append(_cross(t, normal))
    length = sum(_len(_sub(pts[i + 1], pts[i])) for i in range(len(pts) - 1))
    return pts, tangents, normals, binormals, length


def curve_deform(mesh, curve, axis="x", offset=0.0, up=(0, 0, 1),
                 weights=None, name=None):
    """Curve modifier: lay the mesh's ``axis`` along a curve.

    Distance along ``axis`` from the mesh minimum (+ ``offset``)
    becomes arc length along the curve; the other two coordinates
    ride in the parallel-transport frame (first transverse axis ->
    frame normal, second -> binormal), centred on the mesh bounds.
    Past the curve end the frame extends straight.
    """
    _check(mesh)
    ax = _axis(axis)
    others = [i for i in range(3) if i != ax]
    offset = _num(offset, "offset")
    pts, tangents, normals, binormals, length = _curve_points(curve, up=up)
    lo, hi = _bounds(mesh)
    centre = {i: (lo[i] + hi[i]) / 2 for i in others}
    step = length / (len(pts) - 1)

    def fn(v):
        d = (v[ax] - lo[ax]) + offset
        if d <= 0:
            base, tan, nor, bin_ = pts[0], tangents[0], normals[0], binormals[0]
            base = _add(base, _mul(tan, d))
        elif d >= length:
            base, tan, nor, bin_ = pts[-1], tangents[-1], normals[-1], binormals[-1]
            base = _add(base, _mul(tan, d - length))
        else:
            f = d / step
            i = min(int(f), len(pts) - 2)
            fr = f - i
            base = tuple(pts[i][k] + (pts[i + 1][k] - pts[i][k]) * fr
                         for k in range(3))
            nor = _unit(tuple(normals[i][k] + (normals[i + 1][k] - normals[i][k]) * fr
                              for k in range(3)), "curve normal")
            tan = _unit(tuple(tangents[i][k] + (tangents[i + 1][k] - tangents[i][k]) * fr
                              for k in range(3)), "curve tangent")
            bin_ = _cross(tan, nor)
        return _add(base, _add(_mul(nor, v[others[0]] - centre[others[0]]),
                               _mul(bin_, v[others[1]] - centre[others[1]])))

    return _map_vertices(mesh, fn, weights, name or f"{mesh.name}-curve")


def wave_deform(mesh, amplitude=0.1, wavelength=1.0, axis="x",
                direction="z", phase=0.0, weights=None, name=None):
    """Wave modifier: sine displacement along ``direction``."""
    _check(mesh)
    amplitude = _num(amplitude, "amplitude")
    wavelength = _num(wavelength, "wavelength", 0.0, strict_lo=True)
    ax, di = _axis(axis), _axis(direction, "direction")
    if ax == di:
        raise ModifierError("wave direction must differ from axis")
    phase = _num(phase, "phase")

    def fn(v):
        out = list(v)
        out[di] += amplitude * math.sin(
            math.tau * v[ax] / wavelength + phase)
        return tuple(out)

    return _map_vertices(mesh, fn, weights, name or f"{mesh.name}-wave")


# -------------------------------------------------------------- shrinkwrap
def _target_tris(target):
    _check(target, "shrinkwrap target")
    tris = [tri for _fi, tri in target.triangulate()]
    verts = target.vertices
    return verts, tris


def distance_to_mesh(points, target):
    """Exact closest point on a target mesh for each query point.

    Returns list of dicts {distance, point, normal, face} -- ``face``
    is the triangulated face index, ``normal`` its face normal.
    numpy, chunked so big grids stay memory-bounded.
    """
    import numpy as np
    verts, tris = _target_tris(target)
    tri_pts = np.asarray([[verts[i] for i in tri] for tri in tris],
                         dtype="f8")                       # T x 3 x 3
    a, b, c = tri_pts[:, 0], tri_pts[:, 1], tri_pts[:, 2]
    ab, ac = b - a, c - a
    normals = np.cross(ab, ac)
    nl = np.linalg.norm(normals, axis=1)
    normals = normals / np.where(nl < 1e-14, 1.0, nl)[:, None]
    queries = np.asarray([_vec3(p, "query point") for p in points], dtype="f8")
    out = []
    chunk = max(1, int(2_000_000 // max(len(tris), 1)))
    for start in range(0, len(queries), chunk):
        q = queries[start:start + chunk]                    # Q x 3
        # Ericson closest-point-on-triangle, vectorised Q x T
        ap = q[:, None, :] - a[None]
        d1 = np.einsum("qti,ti->qt", ap, ab)
        d2 = np.einsum("qti,ti->qt", ap, ac)
        bp = q[:, None, :] - b[None]
        d3 = np.einsum("qti,ti->qt", bp, ab)
        d4 = np.einsum("qti,ti->qt", bp, ac)
        cp = q[:, None, :] - c[None]
        d5 = np.einsum("qti,ti->qt", cp, ab)
        d6 = np.einsum("qti,ti->qt", cp, ac)
        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4
        # barycentric of the closest point, region by region
        denom = va + vb + vc
        v_bary = np.where(np.abs(denom) < 1e-14, 0.0, vb / np.where(denom == 0, 1, denom))
        w_bary = np.where(np.abs(denom) < 1e-14, 0.0, vc / np.where(denom == 0, 1, denom))
        # edge/vertex regions override the face-interior solution
        def clamp01(x):
            return np.clip(x, 0.0, 1.0)
        # AB edge: vc<=0, d1>=0, d3<=0
        t_ab = clamp01(np.where((d1 - d3) == 0, 0.0, d1 / np.where((d1 - d3) == 0, 1, d1 - d3)))
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        v_bary, w_bary = np.where(m, t_ab, v_bary), np.where(m, 0.0, w_bary)
        # AC edge: vb<=0, d2>=0, d6<=0
        t_ac = clamp01(np.where((d2 - d6) == 0, 0.0, d2 / np.where((d2 - d6) == 0, 1, d2 - d6)))
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        v_bary, w_bary = np.where(m, 0.0, v_bary), np.where(m, t_ac, w_bary)
        # BC edge: va<=0, d4-d3>=0, d5-d6>=0
        den_bc = (d4 - d3) + (d5 - d6)
        t_bc = clamp01(np.where(den_bc == 0, 0.0,
                                (d4 - d3) / np.where(den_bc == 0, 1, den_bc)))
        m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        v_bary = np.where(m, 1.0 - t_bc, v_bary)
        w_bary = np.where(m, t_bc, w_bary)
        # vertices A / B / C
        m = (d1 <= 0) & (d2 <= 0)
        v_bary, w_bary = np.where(m, 0.0, v_bary), np.where(m, 0.0, w_bary)
        m = (d3 >= 0) & (d4 <= d3)
        v_bary, w_bary = np.where(m, 1.0, v_bary), np.where(m, 0.0, w_bary)
        m = (d6 >= 0) & (d5 <= d6)
        v_bary, w_bary = np.where(m, 0.0, v_bary), np.where(m, 1.0, w_bary)
        closest = (a[None] + ab[None] * v_bary[:, :, None]
                   + ac[None] * w_bary[:, :, None])
        dist2 = np.einsum("qti,qti->qt", q[:, None] - closest,
                          q[:, None] - closest)
        best = np.argmin(dist2, axis=1)
        for qi in range(len(q)):
            ti = int(best[qi])
            out.append({
                "distance": float(math.sqrt(dist2[qi, ti])),
                "point": tuple(float(x) for x in closest[qi, ti]),
                "normal": tuple(float(x) for x in normals[ti]),
                "face": ti,
            })
    return out


def _project_points(points, target, direction, both_sides):
    """Ray-cast each point along direction; nearest hit or None."""
    import numpy as np
    verts, tris = _target_tris(target)
    tri_pts = np.asarray([[verts[i] for i in tri] for tri in tris], dtype="f8")
    a, b, c = tri_pts[:, 0], tri_pts[:, 1], tri_pts[:, 2]
    e1, e2 = b - a, c - a
    normals = np.cross(e1, e2)
    nl = np.linalg.norm(normals, axis=1)
    normals = normals / np.where(nl < 1e-14, 1.0, nl)[:, None]
    d = np.asarray(_unit(_vec3(direction, "project direction")), dtype="f8")
    pvec = np.cross(np.broadcast_to(d, e2.shape), e2)
    det = np.einsum("ti,ti->t", e1, pvec)
    ok_tri = np.abs(det) > 1e-12
    inv_det = np.where(ok_tri, 1.0 / np.where(det == 0, 1.0, det), 0.0)
    out = []
    chunk = max(1, int(2_000_000 // max(len(tris), 1)))
    queries = [_vec3(p, "query point") for p in points]
    for start in range(0, len(queries), chunk):
        q = np.asarray(queries[start:start + chunk], dtype="f8")
        tvec = q[:, None, :] - a[None]
        u = np.einsum("qti,ti->qt", tvec, pvec) * inv_det[None]
        qvec = np.cross(tvec, np.broadcast_to(e1, tvec.shape))
        v = np.einsum("i,qti->qt", d, qvec) * inv_det[None]
        t = np.einsum("ti,qti->qt", e2, qvec) * inv_det[None]
        hit = (ok_tri[None] & (u >= -1e-9) & (v >= -1e-9)
               & (u + v <= 1 + 1e-9))
        if not both_sides:
            hit &= t >= 0
        t_abs = np.where(hit, np.abs(t), np.inf)
        best = np.argmin(t_abs, axis=1)
        for qi in range(len(q)):
            ti = int(best[qi])
            if not np.isfinite(t_abs[qi, ti]):
                out.append(None)
            else:
                p = q[qi] + d * t[qi, ti]
                out.append({"distance": float(abs(t[qi, ti])),
                            "point": tuple(float(x) for x in p),
                            "normal": tuple(float(x) for x in normals[ti]),
                            "face": ti})
    return out


def shrinkwrap(mesh, target, mode="nearest_surface", offset=0.0,
               factor=1.0, max_distance=None, direction=(0, 0, -1),
               both_sides=True, weights=None, name=None):
    """Shrinkwrap modifier: pull vertices onto a target surface.

    Modes: ``nearest_surface`` (exact closest triangle point),
    ``nearest_vertex``, ``project`` (ray along ``direction``, nearest
    hit; misses stay put).  ``offset`` lifts along the target face
    normal, ``factor`` blends 0..1 toward the wrapped position,
    ``max_distance`` leaves far vertices untouched, ``weights`` are
    per-vertex factors.  Topology/materials/UVs are preserved.
    """
    _check(mesh)
    _check(target, "shrinkwrap target")
    if mode not in SHRINKWRAP_MODES:
        raise ModifierError(f"mode must be one of {SHRINKWRAP_MODES}, got {mode!r}")
    offset = _num(offset, "offset")
    factor = _num(factor, "factor", 0.0, 1.0)
    if max_distance is not None:
        max_distance = _num(max_distance, "max_distance", 0.0, strict_lo=True)
    if mode == "nearest_surface":
        hits = distance_to_mesh(mesh.vertices, target)
    elif mode == "nearest_vertex":
        hits = []
        for p in mesh.vertices:
            best = min(target.vertices,
                       key=lambda q: _dot(_sub(p, q), _sub(p, q)))
            hits.append({"distance": _len(_sub(p, best)), "point": best,
                         "normal": (0.0, 0.0, 1.0), "face": -1})
    else:
        hits = _project_points(mesh.vertices, target, direction, both_sides)

    def make_fn():
        state = {"i": 0}

        def fn(v):
            hit = hits[state["i"]]
            state["i"] += 1
            if hit is None:
                return v
            if max_distance is not None and hit["distance"] > max_distance:
                return v
            goal = _add(hit["point"], _mul(hit["normal"], offset))
            if factor == 1.0:
                return goal
            return tuple(v[k] + (goal[k] - v[k]) * factor for k in range(3))
        return fn

    return _map_vertices(mesh, make_fn(), weights,
                         name or f"{mesh.name}-shrinkwrap")


# ------------------------------------------------------------------ curves
@dataclass(frozen=True)
class NurbsCurve:
    """Rational B-spline (NURBS) curve, clamped-uniform knots by default.

    ``point(t)`` / ``tangent(t)`` for t in 0..1, ``sample(n)``,
    ``sample_evenly(n)`` (arc-length), ``length()``.  Weights pull the
    curve toward their control point (weight 1 everywhere = plain
    B-spline; a quadratic with weight cos(half-angle) is an exact arc).
    """
    control_points: tuple
    weights: tuple = ()
    degree: int = 3
    knots: tuple = ()

    def __post_init__(self):
        pts = tuple(_vec3(p, "control point") for p in self.control_points)
        if len(pts) < 2:
            raise ModifierError("nurbs_curve needs at least 2 control points")
        degree = _count(self.degree, "degree", 1)
        if degree >= len(pts):
            raise ModifierError(
                f"degree {degree} needs at least {degree + 1} control "
                f"points, got {len(pts)}; lower degree or add points")
        weights = tuple(_num(w, "weight", 0.0, strict_lo=True)
                        for w in (self.weights or (1.0,) * len(pts)))
        if len(weights) != len(pts):
            raise ModifierError(f"weights has {len(weights)} entries for "
                                f"{len(pts)} control points")
        if self.knots:
            knots = tuple(_num(k, "knot") for k in self.knots)
            if len(knots) != len(pts) + degree + 1:
                raise ModifierError(
                    f"knots needs {len(pts) + degree + 1} values "
                    f"(points + degree + 1), got {len(knots)}")
            if any(knots[i + 1] < knots[i] for i in range(len(knots) - 1)):
                raise ModifierError("knots must be non-decreasing")
        else:
            inner = len(pts) - degree - 1
            knots = ((0.0,) * (degree + 1)
                     + tuple((i + 1) / (inner + 1) for i in range(inner))
                     + (1.0,) * (degree + 1))
        object.__setattr__(self, "control_points", pts)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "degree", degree)
        object.__setattr__(self, "knots", knots)

    def _basis(self, t):
        """Non-zero B-spline basis values at t (Cox-de Boor)."""
        n, p, knots = len(self.control_points), self.degree, self.knots
        t = min(max(t, knots[p]), knots[n])
        if t >= knots[n]:
            span = n - 1
        else:
            span = p
            while span < n - 1 and t >= knots[span + 1]:
                span += 1
        basis = [0.0] * (p + 1)
        basis[0] = 1.0
        left, right = [0.0] * (p + 1), [0.0] * (p + 1)
        for j in range(1, p + 1):
            left[j] = t - knots[span + 1 - j]
            right[j] = knots[span + j] - t
            saved = 0.0
            for r in range(j):
                denom = right[r + 1] + left[j - r]
                temp = basis[r] / denom if abs(denom) > 1e-14 else 0.0
                basis[r] = saved + right[r + 1] * temp
                saved = left[j - r] * temp
            basis[j] = saved
        return span, basis

    def point(self, t):
        t = _num(t, "t", 0.0, 1.0)
        span, basis = self._basis(t)
        num = [0.0, 0.0, 0.0]
        den = 0.0
        for r, b in enumerate(basis):
            i = span - self.degree + r
            w = b * self.weights[i]
            den += w
            for k in range(3):
                num[k] += w * self.control_points[i][k]
        return tuple(num[k] / den for k in range(3))

    def tangent(self, t):
        t = _num(t, "t", 0.0, 1.0)
        e = 1e-6
        a = self.point(max(0.0, t - e))
        b = self.point(min(1.0, t + e))
        return _unit(_sub(b, a), "curve tangent")

    def sample(self, count=33):
        count = _count(count, "sample count", 2)
        return [self.point(i / (count - 1)) for i in range(count)]

    def length(self, samples=512):
        pts = self.sample(samples)
        return sum(_len(_sub(pts[i + 1], pts[i]))
                   for i in range(len(pts) - 1))

    def sample_evenly(self, count=33):
        count = _count(count, "sample count", 2)
        dense = self.sample(1025)
        seg = [_len(_sub(dense[i + 1], dense[i]))
               for i in range(len(dense) - 1)]
        total = sum(seg)
        out, acc, idx = [], 0.0, 0
        for s in range(count):
            d = total * s / (count - 1)
            while idx < len(seg) - 1 and acc + seg[idx] < d:
                acc += seg[idx]
                idx += 1
            f = 0.0 if seg[idx] < 1e-14 else (d - acc) / seg[idx]
            out.append(tuple(dense[idx][k]
                             + (dense[idx + 1][k] - dense[idx][k]) * f
                             for k in range(3)))
        return out

    def bounds(self):
        pts = self.sample(257)
        return (tuple(min(p[i] for p in pts) for i in range(3)),
                tuple(max(p[i] for p in pts) for i in range(3)))


def nurbs_curve(control_points, weights=None, degree=3, knots=None):
    return NurbsCurve(tuple(control_points), tuple(weights or ()),
                      degree, tuple(knots or ()))


def curve_bevel_mesh(curve, radius=0.1, profile=None, sides=12,
                     segments=64, taper=None, twist_deg=0.0,
                     capped=True, name="curve-bevel"):
    """Sweep a profile along a curve (Blender curve bevel + taper).

    ``profile`` is a 2D polygon [(u, v), ...] in the frame plane
    (default: circle of ``radius`` with ``sides`` points).  ``taper``
    is (start, end) scale or a callable t -> scale.  ``twist_deg``
    rotates the profile along the length.  Parallel-transport frames
    (no sudden flips).  Returns an IndexedMesh.
    """
    radius = _num(radius, "radius", 0.0, strict_lo=True)
    sides = _count(sides, "sides", 3)
    segments = _count(segments, "segments", 2)
    twist = math.radians(_num(twist_deg, "twist_deg"))
    if profile is None:
        prof = [(radius * math.cos(math.tau * i / sides),
                 radius * math.sin(math.tau * i / sides))
                for i in range(sides)]
    else:
        prof = []
        for p in profile:
            try:
                u, v = float(p[0]), float(p[1])
            except (TypeError, ValueError, IndexError) as exc:
                raise ModifierError(f"profile point must be (u, v), got {p!r}") from exc
            prof.append((u, v))
        if len(prof) < 3:
            raise ModifierError("profile needs at least 3 points")
    pts, _tan, normals, binormals, _length = _curve_points(curve, segments)
    verts, faces = [], []
    for i, base in enumerate(pts):
        t = i / (len(pts) - 1)
        if taper is None:
            s = 1.0
        elif callable(taper):
            s = _num(taper(t), "taper scale", 0.0, strict_lo=True)
        else:
            s = taper[0] + (taper[1] - taper[0]) * t
            s = _num(s, "taper scale", 0.0, strict_lo=True)
        rot = twist * t
        ca, sa = math.cos(rot), math.sin(rot)
        for u, v in prof:
            ru, rv = (u * ca - v * sa) * s, (u * sa + v * ca) * s
            verts.append(_add(base, _add(_mul(normals[i], ru),
                                         _mul(binormals[i], rv))))
    ring = len(prof)
    for i in range(len(pts) - 1):
        for j in range(ring):
            j2 = (j + 1) % ring
            a, b = i * ring + j, i * ring + j2
            faces.append((a, b, b + ring, a + ring))
    if capped:
        faces.append(tuple(reversed(range(ring))))
        base = (len(pts) - 1) * ring
        faces.append(tuple(range(base, base + ring)))
    return IndexedMesh(name, verts, faces)


def text_on_curve(text, curve, size=1.0, depth=0.25, bevel=0.02,
                  bevel_segments=3, offset=None, font=None, name=None):
    """Real beveled glyphs (text3d) bent along a curve (curve modifier).

    The text's width runs along the curve arc; by default it is
    centred on the arc.  Returns an IndexedMesh (triangles).
    """
    from .text3d import text_object
    obj = text_object(text, size=size, depth=depth, bevel=bevel,
                      bevel_segments=bevel_segments, font=font)
    mesh = to_indexed(obj.mesh, name or f"text-{text!r}-on-curve")
    _pts, _t, _n, _b, length = _curve_points(curve)
    lo, hi = _bounds(mesh)
    width = hi[0] - lo[0]
    off = (length - width) / 2 if offset is None else _num(offset, "offset")
    return curve_deform(mesh, curve, axis="x", offset=off,
                        name=name or mesh.name)


def cheat_sheet():
    return (
        "wave19_a07_modifiers -- bevel/deform/shrinkwrap/curves/text\n"
        "  bevel(mesh, width=.08, segments=4, angle_deg=30)  # round edges\n"
        "  simple_deform(mesh, 'bend'|'twist'|'taper'|'stretch',\n"
        "                angle_deg=90, factor=.5, axis='z', limits=(0,1))\n"
        "  lattice_deform(mesh, resolution=(3,3,3), offsets={(1,1,2):(0,0,.3)})\n"
        "  curve_deform(mesh, curve, axis='x')  wave_deform(mesh, .1, 1.0)\n"
        "  shrinkwrap(mesh, target, mode='nearest_surface'|'project',\n"
        "             offset=.02, factor=1, max_distance=None)\n"
        "  nurbs_curve(points, weights=None, degree=3)  .point/.length\n"
        "  curve_bevel_mesh(curve, radius=.09, taper=(1,.25), twist_deg=90)\n"
        "  text_on_curve('ASHEN', curve, size=1.2, depth=.3, bevel=.03)\n"
        "  to_indexed(mesh_data|text_mesh)  to_mesh_data(indexed)\n"
    )
