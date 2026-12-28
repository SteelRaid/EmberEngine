"""Wave 11: Displacement + adaptive subdivision -- for agents.

Blender's Displacement modifier / material displacement and Cycles
adaptive subdivision (dicing), as plain functions over
``scene_graph.IndexedMesh``::

    from ashen_easy.displacement import displace, adaptive_displace
    from ashen_easy.scene_graph import plane_mesh, sphere_mesh
    import math

    bump = lambda x, y, z, u, v: math.exp(-8 * (x * x + y * y))
    terrain = adaptive_displace(plane_mesh("Ground", size=(4, 4)), bump,
                                scale=0.8, tolerance=0.005)
    ball = displace(sphere_mesh("Ball", radius=1.0), 0.1)  # fatter ball

Microdisplacement (Cycles true displacement + adaptive subdivision):
``microdisplace(mesh, height, camera=(0, -6, 4), dicing_rate=1.0)``
makes the error tolerance screen-space -- half a ``dicing_rate``-pixel
at each triangle's camera depth -- so near geometry dices finer than
far geometry and off-screen geometry coarser by ``offscreen_scale``.
``vector_displace`` is Blender's Vector Displacement node (object or
tangent space).  ``measure_heightfield_error`` independently checks a
displaced z-up heightfield against the analytic surface on a finer
barycentric grid than the adaptive estimator uses.

Height sources (``height`` argument):
  * a number            -- constant offset;
  * a callable          -- ``height(x, y, z, u, v) -> float`` evaluated
                           at each (base) vertex;
  * a 2-D grid / numpy array / ``HeightMap`` -- bilinearly sampled by
                           UV (Blender texture displacement; row 0 is
                           v=0).  ``HeightMap(grid, wrap=True)`` tiles;
  * a 1-D sequence      -- one height per input vertex (``displace``
                           only: adaptive needs to evaluate new points).

Displacement is ``pos + direction * scale * (height - midlevel)``,
exactly Blender's strength/midlevel convention.  ``direction`` is
``"normal"`` (smooth area-weighted vertex normals, the default) or an
explicit ``(x, y, z)`` vector (normalised).

Adaptive subdivision is real geometry, not a render-time promise:
triangles are bisected along their longest edge -- every triangle
sharing that edge is split too, so the result stays conforming (no
T-junction cracks; a closed mesh stays closed, Euler characteristic
preserved).  A triangle keeps splitting while its estimated error --
the largest |height(p) - linear-interpolated height(p)| over a
barycentric sample grid inside it, times |scale| -- exceeds ``tolerance``, up
to ``max_levels`` bisections deep / ``max_faces`` triangles.  Flat
regions therefore stay coarse and detail lands where the height field
actually bends, unlike uniform ``mesh_ops.subdivide`` which quadruples
everything.  New vertices sit at chord midpoints of the base surface
(like Simple subdivision) with interpolated UV/normal, then are
displaced by the true height there -- on a strongly curved base mesh
the chord midpoint sits slightly inside the original surface.

Inputs are welded first (split corners would crack apart), never
mutated; UVs and material slots survive.  Stdlib-only, deterministic.
Limit: welding merges UV-seam vertices (first corner's UV wins), so a
UV-sampled height on a seamed mesh (sphere) is wrong across the seam --
use a position-based callable there, as the proof does.
"""
from __future__ import annotations

import heapq
import math

from .mesh_ops import manifold_report, weld
from .scene_graph import IndexedMesh

__all__ = [
    "DisplacementError", "HeightMap", "vertex_normals",
    "displace", "adaptive_displace", "adaptive_displace_report",
    "microdisplace", "microdisplace_report", "vector_displace",
    "measure_heightfield_error",
]


class DisplacementError(ValueError):
    """A displacement mistake with the fix written into the message."""


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _finite(value, what):
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise DisplacementError(
            f"{what} must be a number, got {value!r}.") from None
    if not math.isfinite(out):
        raise DisplacementError(f"{what} must be finite, got {value!r}.")
    return out


def _direction(direction):
    if isinstance(direction, str):
        if direction.lower() in ("normal", "normals"):
            return None
        raise DisplacementError(
            f"direction must be 'normal' or an (x, y, z) vector, got "
            f"{direction!r}. Example: direction=(0, 0, 1).")
    try:
        vec = tuple(float(c) for c in direction)
    except (TypeError, ValueError):
        raise DisplacementError(
            f"direction must be 'normal' or an (x, y, z) vector, got "
            f"{direction!r}.") from None
    if len(vec) != 3 or not all(math.isfinite(c) for c in vec):
        raise DisplacementError(
            f"direction vector needs 3 finite numbers, got {direction!r}.")
    length = math.sqrt(sum(c * c for c in vec))
    if length == 0:
        raise DisplacementError("direction vector must not be (0, 0, 0).")
    return tuple(c / length for c in vec)


def vertex_normals(mesh):
    """Smooth area-weighted vertex normals, one per vertex."""
    acc = [[0.0, 0.0, 0.0] for _ in mesh.vertices]
    for _fi, (a, b, c) in mesh.triangulate():
        pa, pb, pc = mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]
        ux, uy, uz = (pb[i] - pa[i] for i in range(3))
        vx, vy, vz = (pc[i] - pa[i] for i in range(3))
        n = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)
        for i in (a, b, c):
            for k in range(3):
                acc[i][k] += n[k]
    out = []
    for n in acc:
        length = math.sqrt(sum(c * c for c in n))
        out.append(tuple(c / length for c in n) if length > 0
                   else (0.0, 0.0, 1.0))
    return out


def _vertex_uvs(mesh, uv_layer):
    """One UV per vertex (first corner wins), or None if no UV layer."""
    if not mesh.uv_layers:
        return None
    layer = uv_layer or mesh.active_uv or next(iter(mesh.uv_layers))
    if layer not in mesh.uv_layers:
        raise DisplacementError(
            f"uv_layer {layer!r} not on mesh {mesh.name!r}; it has "
            f"{sorted(mesh.uv_layers)}. Example: uv_layer='UVMap'.")
    uvs = [None] * len(mesh.vertices)
    corner = 0
    for face in mesh.faces:
        for v in face:
            if uvs[v] is None:
                uvs[v] = mesh.uv_layers[layer][corner]
            corner += 1
    return [(uv if uv is not None else (0.0, 0.0)) for uv in uvs]


class HeightMap:
    """A 2-D height grid sampled bilinearly by UV (row 0 is v=0)."""

    def __init__(self, grid, wrap=False):
        rows = []
        try:
            raw = grid.tolist() if hasattr(grid, "tolist") else grid
            for row in raw:
                rows.append([_finite(v, "height map value") for v in row])
        except TypeError:
            raise DisplacementError(
                "height map must be a 2-D grid of numbers, e.g. "
                "HeightMap([[0, 1], [1, 0]]).") from None
        if len(rows) < 2 or any(len(r) < 2 for r in rows) or \
                len({len(r) for r in rows}) != 1:
            raise DisplacementError(
                "height map grid must be rectangular and at least 2x2, "
                f"got {len(rows)} row(s) of "
                f"{[len(r) for r in rows]}.")
        self.grid = rows
        self.wrap = bool(wrap)

    @property
    def size(self):
        return (len(self.grid[0]), len(self.grid))

    def sample(self, u, v):
        w, h = self.size
        if self.wrap:
            x, y = (u % 1.0) * w, (v % 1.0) * h
            x0, y0 = int(x) % w, int(y) % h
            x1, y1 = (x0 + 1) % w, (y0 + 1) % h
            fx, fy = x - int(x), y - int(y)
        else:
            x = min(max(u, 0.0), 1.0) * (w - 1)
            y = min(max(v, 0.0), 1.0) * (h - 1)
            x0, y0 = min(int(x), w - 2), min(int(y), h - 2)
            x1, y1 = x0 + 1, y0 + 1
            fx, fy = x - x0, y - y0
        g = self.grid
        return ((g[y0][x0] * (1 - fx) + g[y0][x1] * fx) * (1 - fy) +
                (g[y1][x0] * (1 - fx) + g[y1][x1] * fx) * fy)


def _height_fn(height, n_vertices, adaptive):
    """Normalise a height source to fn(pos, uv) -> float (+ needs_uv)."""
    if isinstance(height, (int, float)) and not isinstance(height, bool):
        value = _finite(height, "height")
        return (lambda pos, uv: value), False
    if isinstance(height, HeightMap):
        return (lambda pos, uv: height.sample(uv[0], uv[1])), True
    if callable(height):
        def fn(pos, uv):
            return _finite(height(pos[0], pos[1], pos[2], uv[0], uv[1]),
                           "height callable result")
        return fn, False
    # sequences: 2-D grid, or 1-D per-vertex (displace only)
    try:
        raw = height.tolist() if hasattr(height, "tolist") else list(height)
    except TypeError:
        raise DisplacementError(
            "height must be a number, a callable(x, y, z, u, v), a 2-D "
            f"height grid, or per-vertex heights; got {height!r}.") from None
    if raw and isinstance(raw[0], (list, tuple)):
        hmap = HeightMap(raw)
        return (lambda pos, uv: hmap.sample(uv[0], uv[1])), True
    if adaptive:
        raise DisplacementError(
            "adaptive_displace cannot use per-vertex heights (new "
            "vertices need a height too). Fix: pass a callable or a "
            "2-D height grid, or use displace() for per-vertex heights.")
    values = [_finite(v, "per-vertex height") for v in raw]
    if len(values) != n_vertices:
        raise DisplacementError(
            f"per-vertex heights: got {len(values)}, mesh has "
            f"{n_vertices} vertices after welding. Fix: one height "
            "per vertex, or pass a callable / height grid.")
    return values, False   # sentinel: indexed, not called


def _prepare(mesh, height, scale, midlevel, direction, uv_layer, adaptive):
    if not isinstance(mesh, IndexedMesh):
        raise DisplacementError(
            f"mesh must be a scene_graph.IndexedMesh, got {mesh!r}. "
            "Example: displace(plane_mesh('Ground'), 0.2).")
    scale = _finite(scale, "scale")
    midlevel = _finite(midlevel, "midlevel")
    vec = _direction(direction)
    welded = weld(mesh)
    uvs = _vertex_uvs(welded, uv_layer)
    fn, needs_uv = _height_fn(height, len(welded.vertices), adaptive)
    if needs_uv and uvs is None:
        raise DisplacementError(
            f"height grid needs UVs but mesh {mesh.name!r} has no UV "
            "layer. Fix: add one, or pass a callable height.")
    if uvs is None:
        uvs = [(0.0, 0.0)] * len(welded.vertices)
    return welded, uvs, fn, scale, midlevel, vec


def _offset(pos, normal, vec, amount):
    d = vec if vec is not None else normal
    return tuple(pos[i] + d[i] * amount for i in range(3))


# --------------------------------------------------------------------------
# plain displacement
# --------------------------------------------------------------------------
def displace(mesh, height, scale=1.0, midlevel=0.0, direction="normal",
             uv_layer=None, name=None):
    """Displace every vertex: pos + dir * scale * (height - midlevel).

    ``height``: number / callable(x, y, z, u, v) / 2-D grid sampled by
    UV / one value per (welded) vertex.  Topology, UVs and materials
    are preserved; the input is welded first and never mutated.
    """
    welded, uvs, fn, scale, midlevel, vec = _prepare(
        mesh, height, scale, midlevel, direction, uv_layer, False)
    normals = vertex_normals(welded)
    verts = []
    for i, pos in enumerate(welded.vertices):
        h = fn[i] if isinstance(fn, list) else fn(pos, uvs[i])
        verts.append(_offset(pos, normals[i], vec,
                             scale * (h - midlevel)))
    return IndexedMesh(
        (name or f"{mesh.name}_displaced")[:63], verts, welded.faces,
        uv_layers=welded.uv_layers or None,
        face_materials=welded.face_materials,
        material_slots=[s.copy() for s in welded.material_slots])


# --------------------------------------------------------------------------
# adaptive subdivision + displacement
# --------------------------------------------------------------------------
def _adaptive_core(mesh, height, scale, midlevel, tolerance, tol_fn,
                   max_levels, max_faces, direction, uv_layer, name,
                   suffix):
    """Shared adaptive engine.  ``tol_fn(centroid) -> tolerance`` for
    screen-space (microdisplacement) mode, else constant ``tolerance``.
    Each triangle carries its own tolerance; the heap splits the
    worst error/tolerance ratio first."""
    if tol_fn is None:
        tolerance = _finite(tolerance, "tolerance")
        if tolerance <= 0:
            raise DisplacementError(
                f"tolerance must be > 0, got {tolerance!r}. "
                "Example: tolerance=0.005 (smaller = more triangles).")
    if not isinstance(max_levels, int) or isinstance(max_levels, bool) \
            or not 0 <= max_levels <= 24:
        raise DisplacementError(
            f"max_levels must be a whole number 0..24, got {max_levels!r}.")
    if not isinstance(max_faces, int) or max_faces < 1:
        raise DisplacementError(
            f"max_faces must be a positive whole number, got {max_faces!r}.")
    welded, uvs, fn, scale, midlevel, vec = _prepare(
        mesh, height, scale, midlevel, direction, uv_layer, True)
    base = list(welded.vertices)
    normals = vertex_normals(welded)
    heights = [fn(p, uv) for p, uv in zip(base, uvs)]

    # triangles: id -> [a, b, c, material, level, error, tolerance]
    tris, heap, next_id = {}, [], 0
    edge_tris = {}   # (min, max) -> {tri ids}, for O(1) crack-free splits

    # Barycentric sample points (quarter steps): a long thin triangle
    # can hide a bump between its edge midpoints, so probe the whole
    # interior against the linear interpolation of corner heights.
    _samples = [(i / 4, j / 4, 1 - i / 4 - j / 4)
                for i in range(5) for j in range(5 - i)
                if (i, j) not in ((0, 0), (4, 0), (0, 4))]

    def error_of(a, b, c):
        # hot loop: locals bound once, no generator expressions
        pa, pb, pc = base[a], base[b], base[c]
        ua, ub, uc = uvs[a], uvs[b], uvs[c]
        ha, hb, hc = heights[a], heights[b], heights[c]
        worst = 0.0
        for wa, wb, wc in _samples:
            pos = (wa * pa[0] + wb * pb[0] + wc * pc[0],
                   wa * pa[1] + wb * pb[1] + wc * pc[1],
                   wa * pa[2] + wb * pb[2] + wc * pc[2])
            uv = (wa * ua[0] + wb * ub[0] + wc * uc[0],
                  wa * ua[1] + wb * ub[1] + wc * uc[1])
            err = abs(fn(pos, uv) - (wa * ha + wb * hb + wc * hc))
            if err > worst:
                worst = err
        return worst * abs(scale)

    # Refinement depth is measured by longest-edge length, not split
    # lineage: conforming splits can cut a needle triangle across its
    # short edge many times (level inflates, long edge untouched), and
    # a lineage cap would then strand it over tolerance forever.
    ref_edge = 0.0
    for _fi, (a, b, c) in welded.triangulate():
        for e in ((a, b), (b, c), (c, a)):
            ref_edge = max(ref_edge, math.sqrt(
                sum((base[e[0]][k] - base[e[1]][k]) ** 2
                    for k in range(3))))
    ref_edge = ref_edge or 1.0

    def add_tri(a, b, c, mat, level):
        nonlocal next_id
        err = error_of(a, b, c)   # always: capped tris report honestly
        if tol_fn is None:
            tol = tolerance
        else:
            centroid = tuple((base[a][k] + base[b][k] + base[c][k]) / 3
                             for k in range(3))
            tol = tol_fn(centroid)
        tris[next_id] = [a, b, c, mat, level, err, tol]
        longest_sq = 0.0
        for e in ((a, b), (b, c), (c, a)):
            edge_tris.setdefault((min(e), max(e)), set()).add(next_id)
            p, q = base[e[0]], base[e[1]]
            longest_sq = max(longest_sq, (p[0] - q[0]) ** 2
                             + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2)
        longest = math.sqrt(longest_sq)
        edge_depth = (math.log2(ref_edge / longest)
                      if longest > 0 else float("inf"))
        # No lineage cap: a needle thinned by conforming splits can
        # legitimately reach lineage 64+ at edge_depth ~5, and it must
        # still split its own longest edge.  edge_depth + max_faces
        # bound the work (faces only ever increase).
        if err > tol and edge_depth < max_levels:
            heapq.heappush(heap, (-err / tol, next_id))
        next_id += 1

    for fi, (a, b, c) in welded.triangulate():
        if len({a, b, c}) == 3:
            add_tri(a, b, c, welded.face_materials[fi], 0)
    input_faces = len(tris)
    if input_faces > max_faces:
        raise DisplacementError(
            f"mesh already has {input_faces:,} triangles, over "
            f"max_faces={max_faces:,}. Fix: raise max_faces.")

    midpoint_cache = {}

    def midpoint(i, j):
        key = (min(i, j), max(i, j))
        if key not in midpoint_cache:
            pos = tuple((base[i][k] + base[j][k]) / 2 for k in range(3))
            uv = ((uvs[i][0] + uvs[j][0]) / 2, (uvs[i][1] + uvs[j][1]) / 2)
            n = tuple(normals[i][k] + normals[j][k] for k in range(3))
            length = math.sqrt(sum(c * c for c in n))
            base.append(pos)
            uvs.append(uv)
            normals.append(tuple(c / length for c in n) if length > 0
                           else normals[i])
            heights.append(fn(pos, uv))
            midpoint_cache[key] = len(base) - 1
        return midpoint_cache[key]

    bisections = 0
    while heap and len(tris) + 2 <= max_faces:
        _neg, tid = heapq.heappop(heap)
        tri = tris.get(tid)
        if tri is None or tri[5] <= tri[6]:
            continue
        a, b, c, _mat, _lvl, _err, _tol = tri
        # longest edge of the worst triangle; split EVERY triangle
        # sharing it so no T-junction crack opens.
        edge = max(((a, b), (b, c), (c, a)),
                   key=lambda e: sum((base[e[0]][k] - base[e[1]][k]) ** 2
                                     for k in range(3)))
        sharing = list(edge_tris.get((min(edge), max(edge)), ()))
        if len(tris) + len(sharing) > max_faces:
            break
        m = midpoint(*edge)
        for t in sharing:
            x, y, z, mat, lvl, _e, _t = tris.pop(t)
            for e in ((x, y), (y, z), (z, x)):
                edge_tris[(min(e), max(e))].discard(t)
            # keep winding: walk the triangle, cut edge (p, q) at m
            ring = [x, y, z]
            for k in range(3):
                p, q, r = ring[k], ring[(k + 1) % 3], ring[(k + 2) % 3]
                if {p, q} == set(edge):
                    add_tri(p, m, r, mat, lvl + 1)
                    add_tri(m, q, r, mat, lvl + 1)
                    break
        bisections += 1

    faces, face_mats, corner_uvs = [], [], []
    for a, b, c, mat, _lvl, _err, _tol in tris.values():
        faces.append((a, b, c))
        face_mats.append(mat)
        corner_uvs.extend([uvs[a], uvs[b], uvs[c]])
    verts = [_offset(base[i], normals[i], vec, scale * (heights[i] - midlevel))
             for i in range(len(base))]
    out = IndexedMesh(
        (name or f"{mesh.name}_{suffix}")[:63], verts, faces,
        uv_layers={"UVMap": corner_uvs} if welded.uv_layers else None,
        face_materials=face_mats,
        material_slots=[s.copy() for s in welded.material_slots])
    report = {
        "input_faces": input_faces,
        "output_faces": len(faces),
        "output_vertices": len(verts),
        "bisections": bisections,
        "max_level": max((t[4] for t in tris.values()), default=0),
        "tolerance": tolerance,
        "tolerance_min": min((t[6] for t in tris.values()), default=0.0),
        "tolerance_max": max((t[6] for t in tris.values()), default=0.0),
        "max_error_estimate": max((t[5] for t in tris.values()), default=0.0),
        "max_error_ratio": max((t[5] / t[6] for t in tris.values()),
                               default=0.0),
        "capped": any(t[5] > t[6] for t in tris.values()),
        "manifold": manifold_report(out),
    }
    return out, report


def adaptive_displace_report(mesh, height, scale=1.0, midlevel=0.0,
                             tolerance=0.01, max_levels=14,
                             max_faces=100_000, direction="normal",
                             uv_layer=None, name=None):
    """Adaptive-subdivide where the height field bends, then displace.

    Returns ``(mesh, report)``; report carries input/output counts,
    bisections, deepest level, final error estimate and the manifold
    census.  ``tolerance`` is in world units of displaced height.
    """
    return _adaptive_core(mesh, height, scale, midlevel, tolerance,
                          None, max_levels, max_faces, direction,
                          uv_layer, name, "adaptive")


def adaptive_displace(mesh, height, **kwargs):
    """``adaptive_displace_report`` without the report (mesh only)."""
    return adaptive_displace_report(mesh, height, **kwargs)[0]


# --------------------------------------------------------------------------
# microdisplacement: screen-space adaptive dicing (Cycles-style)
# --------------------------------------------------------------------------
def _vec3(value, what):
    try:
        vec = tuple(float(c) for c in value)
    except (TypeError, ValueError):
        raise DisplacementError(
            f"{what} must be an (x, y, z) vector, got {value!r}.") from None
    if len(vec) != 3 or not all(math.isfinite(c) for c in vec):
        raise DisplacementError(
            f"{what} needs 3 finite numbers, got {value!r}.")
    return vec


def _sub(a, b):
    return tuple(a[i] - b[i] for i in range(3))


def _dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _unit(vec, what):
    length = math.sqrt(_dot(vec, vec))
    if length == 0:
        raise DisplacementError(f"{what} must not be the zero vector.")
    return tuple(c / length for c in vec)


def microdisplace_report(mesh, height, camera=(0.0, -6.0, 4.0),
                         look_at=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0),
                         resolution=(1920, 1080), fov_degrees=50.0,
                         dicing_rate=1.0, offscreen_scale=4.0,
                         scale=1.0, midlevel=0.0, max_levels=20,
                         max_faces=100_000, direction="normal",
                         uv_layer=None, name=None):
    """Cycles-style microdisplacement: true displacement whose dicing
    tolerance is screen-space.

    A triangle keeps splitting while its height error exceeds half a
    ``dicing_rate``-pixel at its camera depth
    (``0.5 * dicing_rate * depth / focal_px`` world units), so the
    same mesh dices fine near the camera and coarse far away, unlike
    ``adaptive_displace``'s fixed world tolerance.  Triangles outside
    the frame get up to ``offscreen_scale`` times the tolerance, as
    in Cycles, ramped in over one half-frame outside the frustum (a
    hard step at the frame edge thins neighbour triangles into
    needles that never meet tolerance).  Flat
    regions stay coarse at any distance -- this dices by displaced
    height error, not by raw edge length, so it is cheaper than
    Cycles' uniform micropolygon dicing and the report's
    ``edge_px`` stats say so honestly.

    Returns ``(mesh, report)``; the report adds camera/dicing fields,
    ``tolerance_at_look_at``, ``max_error_ratio`` (<= 1 means every
    triangle met its screen-space tolerance) and projected edge
    lengths in pixels for the output mesh.
    """
    cam = _vec3(camera, "camera")
    target = _vec3(look_at, "look_at")
    up_vec = _vec3(up, "up")
    if cam == target:
        raise DisplacementError(
            "camera and look_at must differ. Example: "
            "camera=(0, -6, 4), look_at=(0, 0, 0).")
    forward = _unit(_sub(target, cam), "look_at - camera")
    right_raw = _cross(forward, up_vec)
    if math.sqrt(_dot(right_raw, right_raw)) < 1e-9:
        raise DisplacementError(
            "up must not be parallel to the view direction; pick "
            "another up, e.g. up=(0, 1, 0) for a top-down camera.")
    right = _unit(right_raw, "right")
    true_up = _cross(right, forward)
    try:
        res_x, res_y = (int(resolution[0]), int(resolution[1]))
    except (TypeError, ValueError, IndexError):
        raise DisplacementError(
            f"resolution must be (width, height), got {resolution!r}."
        ) from None
    if res_x < 1 or res_y < 1:
        raise DisplacementError(
            f"resolution must be positive, got {resolution!r}.")
    fov = _finite(fov_degrees, "fov_degrees")
    if not 1.0 <= fov <= 179.0:
        raise DisplacementError(
            f"fov_degrees must be 1..179, got {fov_degrees!r}.")
    dicing = _finite(dicing_rate, "dicing_rate")
    if dicing <= 0:
        raise DisplacementError(
            f"dicing_rate must be > 0 pixels, got {dicing_rate!r}. "
            "Example: dicing_rate=1.0 (smaller = finer).")
    offscreen = _finite(offscreen_scale, "offscreen_scale")
    if offscreen < 1.0:
        raise DisplacementError(
            f"offscreen_scale must be >= 1, got {offscreen_scale!r}.")
    focal_px = (res_y / 2.0) / math.tan(math.radians(fov) / 2.0)

    def tol_fn(centroid):
        rel = _sub(centroid, cam)
        depth = _dot(rel, forward)
        if depth > 0:
            ndc_x = focal_px * _dot(rel, right) / depth / (res_x / 2.0)
            ndc_y = focal_px * _dot(rel, true_up) / depth / (res_y / 2.0)
            # Ramp the offscreen factor in over one half-frame outside
            # the frustum: a hard tolerance step at the frame edge
            # makes one side refine ~offscreen_scale times deeper and
            # conforming splits then thin the neighbour triangles
            # into needles that never meet tolerance.
            outside = max(abs(ndc_x), abs(ndc_y)) - 1.0
            factor = 1.0 + (offscreen - 1.0) * min(1.0, max(0.0, outside))
            dist = depth
        else:
            factor = offscreen
            dist = math.sqrt(_dot(rel, rel)) or 1.0
        return 0.5 * dicing * dist / focal_px * factor

    out, report = _adaptive_core(
        mesh, height, scale, midlevel, None, tol_fn, max_levels,
        max_faces, direction, uv_layer, name, "microdisplaced")
    look_dist = math.sqrt(_dot(_sub(target, cam), _sub(target, cam)))
    # projected output edge lengths (pixels): micropolygon size proof
    edges = set()
    for _fi, (a, b, c) in out.triangulate():
        for e in ((a, b), (b, c), (c, a)):
            edges.add((min(e), max(e)))

    def project(p):
        rel = _sub(p, cam)
        depth = _dot(rel, forward)
        if depth <= 0:
            return None
        return (focal_px * _dot(rel, right) / depth,
                focal_px * _dot(rel, true_up) / depth)

    lengths = []
    for a, b in edges:
        pa, pb = project(out.vertices[a]), project(out.vertices[b])
        if pa is not None and pb is not None:
            lengths.append(math.hypot(pa[0] - pb[0], pa[1] - pb[1]))
    lengths.sort()
    if lengths:
        edge_px = {
            "count": len(lengths),
            "median": lengths[len(lengths) // 2],
            "p95": lengths[min(len(lengths) - 1,
                                int(0.95 * len(lengths)))],
            "max": lengths[-1],
        }
    else:
        edge_px = {"count": 0, "median": None, "p95": None, "max": None}
    report.update({
        "camera": list(cam), "look_at": list(target),
        "resolution": [res_x, res_y], "fov_degrees": fov,
        "focal_px": focal_px, "dicing_rate": dicing,
        "offscreen_scale": offscreen,
        "tolerance_at_look_at": 0.5 * dicing * look_dist / focal_px,
        "edge_px": edge_px,
    })
    return out, report


def microdisplace(mesh, height, **kwargs):
    """``microdisplace_report`` without the report (mesh only)."""
    return microdisplace_report(mesh, height, **kwargs)[0]


# --------------------------------------------------------------------------
# vector displacement (Blender Vector Displacement node)
# --------------------------------------------------------------------------
def _vertex_tangents(mesh, uvs, normals):
    """Per-vertex tangent frame from UV gradients, orthonormalised
    against the smooth normal.  Returns (tangents, bitangents)."""
    acc = [[0.0, 0.0, 0.0] for _ in mesh.vertices]
    for _fi, (a, b, c) in mesh.triangulate():
        pa, pb, pc = mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]
        e1, e2 = _sub(pb, pa), _sub(pc, pa)
        du1, dv1 = uvs[b][0] - uvs[a][0], uvs[b][1] - uvs[a][1]
        du2, dv2 = uvs[c][0] - uvs[a][0], uvs[c][1] - uvs[a][1]
        det = du1 * dv2 - du2 * dv1
        if abs(det) < 1e-12:
            continue
        tangent = tuple((e1[k] * dv2 - e2[k] * dv1) / det
                        for k in range(3))
        for i in (a, b, c):
            for k in range(3):
                acc[i][k] += tangent[k]
    tangents, bitangents = [], []
    for i, raw in enumerate(acc):
        n = normals[i]
        # Gram-Schmidt: strip the normal component
        d = _dot(raw, n)
        t = tuple(raw[k] - d * n[k] for k in range(3))
        if math.sqrt(_dot(t, t)) < 1e-12:
            raise DisplacementError(
                f"vertex {i} has no usable UV tangent (degenerate "
                "UVs). Fix: fix the UV layer, or use space='object'.")
        t = _unit(t, "tangent")
        tangents.append(t)
        bitangents.append(_cross(n, t))
    return tangents, bitangents


def vector_displace(mesh, vectors, scale=1.0, midlevel=0.0,
                    space="object", uv_layer=None, name=None):
    """Blender Vector Displacement: ``pos + scale * (vector - midlevel)``.

    ``vectors``: a constant ``(x, y, z)``, one vector per (welded)
    vertex, or ``callable(x, y, z, u, v) -> (x, y, z)``.  ``space``
    is ``"object"`` (mesh-local axes; ``"world"`` is the same here --
    no object transform is applied) or ``"tangent"`` (x along the UV
    tangent, y along the bitangent, z along the smooth normal, the
    space tangent-space vector displacement maps are baked in).
    Topology, UVs and materials survive; input is welded, not mutated.
    """
    if not isinstance(mesh, IndexedMesh):
        raise DisplacementError(
            f"mesh must be a scene_graph.IndexedMesh, got {mesh!r}.")
    scale = _finite(scale, "scale")
    midlevel = _finite(midlevel, "midlevel")
    if not isinstance(space, str) or space.lower() not in (
            "object", "world", "tangent"):
        raise DisplacementError(
            f"space must be 'object', 'world' or 'tangent', got "
            f"{space!r}.")
    space = space.lower()
    welded = weld(mesh)
    uvs = _vertex_uvs(welded, uv_layer)
    if space == "tangent" and uvs is None:
        raise DisplacementError(
            f"space='tangent' needs UVs but mesh {mesh.name!r} has "
            "no UV layer. Fix: add one, or use space='object'.")
    if uvs is None:
        uvs = [(0.0, 0.0)] * len(welded.vertices)
    normals = vertex_normals(welded)
    if space == "tangent":
        tangents, bitangents = _vertex_tangents(welded, uvs, normals)
    # normalise the vector source to a per-vertex list
    if callable(vectors):
        raw = [vectors(p[0], p[1], p[2], uv[0], uv[1])
               for p, uv in zip(welded.vertices, uvs)]
    else:
        try:
            seq = list(vectors)
        except TypeError:
            raise DisplacementError(
                "vectors must be an (x, y, z) triple, one triple per "
                f"vertex, or a callable; got {vectors!r}.") from None
        if seq and all(isinstance(c, (int, float))
                       and not isinstance(c, bool) for c in seq):
            raw = [seq] * len(welded.vertices)   # constant vector
        else:
            raw = seq
            if len(raw) != len(welded.vertices):
                raise DisplacementError(
                    f"per-vertex vectors: got {len(raw)}, mesh has "
                    f"{len(welded.vertices)} vertices after welding. "
                    "Fix: one (x, y, z) per vertex, a constant triple, "
                    "or a callable.")
    verts = []
    for i, pos in enumerate(welded.vertices):
        vec = _vec3(raw[i], f"vector {i}")
        offset = tuple(scale * (vec[k] - midlevel) for k in range(3))
        if space == "tangent":
            offset = tuple(
                tangents[i][k] * offset[0]
                + bitangents[i][k] * offset[1]
                + normals[i][k] * offset[2] for k in range(3))
        verts.append(tuple(pos[k] + offset[k] for k in range(3)))
    return IndexedMesh(
        (name or f"{mesh.name}_vector_displaced")[:63], verts,
        welded.faces, uv_layers=welded.uv_layers or None,
        face_materials=welded.face_materials,
        material_slots=[s.copy() for s in welded.material_slots])


# --------------------------------------------------------------------------
# independent verification
# --------------------------------------------------------------------------
def measure_heightfield_error(mesh, exact, samples=20):
    """True surface error of a displaced z-up heightfield mesh.

    Samples every triangle on a barycentric grid of ``samples``
    subdivisions per edge (far finer than the adaptive estimator's
    quarter steps, and against the *output* mesh, not the estimator's
    internal state) and compares interpolated z with ``exact(x, y)``.
    Returns ``{max, rms, mean, points}``.  Only valid where the exact
    surface is a heightfield z = exact(x, y) (terrain-style).
    """
    if not isinstance(samples, int) or isinstance(samples, bool) \
            or samples < 1:
        raise DisplacementError(
            f"samples must be a positive whole number, got {samples!r}.")
    if not callable(exact):
        raise DisplacementError(
            f"exact must be callable(x, y) -> z, got {exact!r}.")
    worst = total = total_sq = 0.0
    points = 0
    for _fi, (a, b, c) in mesh.triangulate():
        pa, pb, pc = mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]
        for i in range(samples + 1):
            for j in range(samples + 1 - i):
                wa, wb = i / samples, j / samples
                wc = 1.0 - wa - wb
                x = wa * pa[0] + wb * pb[0] + wc * pc[0]
                y = wa * pa[1] + wb * pb[1] + wc * pc[1]
                z = wa * pa[2] + wb * pb[2] + wc * pc[2]
                err = abs(z - _finite(exact(x, y), "exact(x, y) result"))
                worst = max(worst, err)
                total += err
                total_sq += err * err
                points += 1
    if points == 0:
        raise DisplacementError("mesh has no triangles to measure.")
    return {"max": worst, "mean": total / points,
            "rms": math.sqrt(total_sq / points), "points": points}
