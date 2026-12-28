"""Mesh ops wave 6: Boolean, (voxel) Remesh, Subdivision -- for agents.

The three Blender mesh operations geometry_nodes.py used to list as
missing, as plain functions over ``scene_graph.IndexedMesh`` (and as
geometry nodes: ``g.boolean(a, b, operation="difference")``,
``g.remesh(geo, voxel_size=0.08)``, ``g.subdivision(geo, levels=2)``)::

    from ashen_easy.mesh_ops import boolean, remesh, subdivide
    from ashen_easy.scene_graph import box_mesh, sphere_mesh
    from ashen_easy.geometry_nodes import transform_geometry, Geometry

    cube = box_mesh("Cube", size=(2, 2, 2))            # base at z=0
    ball = sphere_mesh("Ball", radius=0.8, segments=24, rings=16)
    ball = transform_geometry(Geometry(mesh=ball),
                              translate=(0, 0, 0.7)).mesh
    carved = boolean(cube, ball, operation="difference", resolution=48)
    print(mesh_volume(carved), is_closed(carved))

How Boolean / voxel Remesh work (honest version): both meshes are
sampled as signed-distance fields on a regular grid (sign exact by
scanline ray casting; distance to a dense surface sampling, scipy
cKDTree when importable else numpy chunks -- numpy is required for
boolean/remesh, as in liquid.py), the fields
are combined (union=min, intersect=max, difference=max(a,-b), optional
smooth-union blend), and the zero surface is extracted with naive
surface nets (one vertex per sign-changing cell, quads around
sign-changing grid edges).  That is a REAL watertight result whose
accuracy is bounded by the grid: sharp edges come back slightly
rounded at about one voxel, thin features thinner than a voxel can
vanish, and the output is all-quads with box-projected UVs and the two
input material slots (each face takes the slot of whichever input
surface it lies on).  It is NOT Blender's exact (Manifold) boolean:
no exact intersection curves, no preserved sharp edges / original
topology.  Raise ``resolution`` (or lower ``voxel_size``) for detail;
cost is roughly cubic, so a hard cap refuses silly grids loudly.

Subdivision is exact topology, no grid: Catmull-Clark (quads/ngons,
the Blender default), Loop (triangles; ngons are fan-triangulated
first), and Simple (midpoint, shape-preserving).  Inputs are welded
by position first (box_mesh/sphere_mesh split corners for UVs), UVs
are interpolated per corner, child faces inherit the parent material
slot.  No creases / edge sharpness yet.  Everything stdlib-only,
deterministic, never mutates its inputs.
"""
from __future__ import annotations

import math

from .scene_graph import IndexedMesh, MaterialSlot

__all__ = [
    "MeshOpError", "boolean", "remesh", "subdivide", "weld",
    "mesh_volume", "mesh_area", "is_closed", "manifold_report",
    "smooth_mesh", "BOOLEAN_OPERATIONS", "SUBDIVISION_MODES",
]

BOOLEAN_OPERATIONS = ("union", "difference", "intersect")
SUBDIVISION_MODES = ("catmull_clark", "loop", "simple")
_MAX_SAMPLES = 2_200_000          # ~130^3 grid points, python-speed guard
_MAX_FACES = 1_500_000


class MeshOpError(ValueError):
    """A mesh-op mistake with the fix written into the message."""


# --------------------------------------------------------------------------
# small vector helpers
# --------------------------------------------------------------------------
def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _avg(points):
    n = len(points)
    return tuple(sum(p[i] for p in points) / n for i in range(3))


def _check_mesh(mesh, what="mesh"):
    if not isinstance(mesh, IndexedMesh):
        raise MeshOpError(
            f"{what} must be a scene_graph.IndexedMesh, got {mesh!r}. "
            "Example: boolean(box_mesh('Cube'), sphere_mesh('Ball')).")
    return mesh


# --------------------------------------------------------------------------
# weld / measure / manifold
# --------------------------------------------------------------------------
def weld(mesh, tolerance=1e-6):
    """Merge vertices closer than ``tolerance``; drop degenerate faces.

    Split corners (box_mesh has 24 verts for 8 corners) become shared,
    which every topology op here needs.  Corner UVs and face
    attributes/materials survive; point/corner attributes are dropped
    (they cannot survive a merge unambiguously)."""
    _check_mesh(mesh)
    if not isinstance(tolerance, (int, float)) or tolerance <= 0:
        raise MeshOpError(f"weld tolerance must be > 0, got {tolerance!r}.")
    index, vertices, remap = {}, [], []
    for v in mesh.vertices:
        key = tuple(round(c / tolerance) for c in v)
        if key not in index:
            index[key] = len(vertices)
            vertices.append(v)
        remap.append(index[key])
    corner_start, start = [], 0
    for face in mesh.faces:
        corner_start.append(start)
        start += len(face)
    faces, face_materials, uv_layers = [], [], {k: [] for k in mesh.uv_layers}
    face_attrs = {k: [] for k in mesh.attributes.get("face", {})}
    for fi, face in enumerate(mesh.faces):
        # collapse corners that welded together (sphere poles: a quad
        # with two pole corners becomes the triangle it really is)
        kept = [k for k, i in enumerate(face)
                if remap[i] != remap[face[k - 1]]]
        new_face = tuple(remap[face[k]] for k in kept)
        if len(new_face) < 3 or len(set(new_face)) != len(new_face):
            continue                      # degenerate after welding
        pts = [vertices[i] for i in new_face]
        if _polygon_area2(pts) < 1e-14:
            continue
        faces.append(new_face)
        face_materials.append(mesh.face_materials[fi])
        for layer, uvs in mesh.uv_layers.items():
            base = corner_start[fi]
            uv_layers[layer].extend(uvs[base + k] for k in kept)
        for name, values in mesh.attributes.get("face", {}).items():
            face_attrs[name].append(values[fi])
    if not faces:
        raise MeshOpError(
            f"weld({mesh.name!r}) left no faces -- the mesh is degenerate "
            "or tolerance is larger than the mesh. Fix: smaller tolerance.")
    used = sorted({i for f in faces for i in f})
    compact = {old: new for new, old in enumerate(used)}
    return IndexedMesh(
        mesh.name, [vertices[i] for i in used],
        [tuple(compact[i] for i in f) for f in faces],
        uv_layers=uv_layers or None, face_materials=face_materials,
        material_slots=[s.copy() for s in mesh.material_slots],
        attributes={"face": face_attrs} if face_attrs else None)


def _polygon_area2(pts):
    nx = ny = nz = 0.0
    for k, p in enumerate(pts):
        q = pts[(k + 1) % len(pts)]
        nx += (p[1] - q[1]) * (p[2] + q[2])
        ny += (p[2] - q[2]) * (p[0] + q[0])
        nz += (p[0] - q[0]) * (p[1] + q[1])
    return math.sqrt(nx * nx + ny * ny + nz * nz)


def mesh_volume(mesh):
    """Signed volume (positive = outward winding, closed mesh)."""
    _check_mesh(mesh)
    total = 0.0
    for _fi, (a, b, c) in mesh.triangulate():
        total += _dot(mesh.vertices[a],
                      _cross(mesh.vertices[b], mesh.vertices[c])) / 6.0
    return total


def mesh_area(mesh):
    _check_mesh(mesh)
    total = 0.0
    for _fi, tri in mesh.triangulate():
        a, b, c = (mesh.vertices[i] for i in tri)
        total += 0.5 * math.sqrt(_dot(_cross(_sub(b, a), _sub(c, a)),
                                      _cross(_sub(b, a), _sub(c, a))))
    return total


def manifold_report(mesh):
    """Edge census after welding: closed / boundary / non-manifold."""
    welded = weld(mesh)
    edges = {}
    for face in welded.faces:
        for k, a in enumerate(face):
            b = face[(k + 1) % len(face)]
            edges.setdefault((min(a, b), max(a, b)), []).append((a, b))
    boundary = sum(1 for v in edges.values() if len(v) == 1)
    nonmanifold = sum(1 for v in edges.values() if len(v) > 2)
    flipped = sum(1 for v in edges.values()
                  if len(v) == 2 and v[0] == v[1])
    return {"vertices": len(welded.vertices), "faces": len(welded.faces),
            "edges": len(edges), "boundary_edges": boundary,
            "nonmanifold_edges": nonmanifold, "flipped_edges": flipped,
            "closed": boundary == 0 and nonmanifold == 0,
            "euler": len(welded.vertices) - len(edges) + len(welded.faces)}


def is_closed(mesh):
    return manifold_report(mesh)["closed"]


def smooth_mesh(mesh, iterations=1, factor=0.5):
    """Taubin smoothing (lambda/mu pair, so volume barely shrinks)."""
    _check_mesh(mesh)
    if not isinstance(iterations, int) or iterations < 0:
        raise MeshOpError(
            f"smooth iterations must be a whole number >= 0, got "
            f"{iterations!r}. Example: smooth_mesh(mesh, iterations=3).")
    welded = weld(mesh)
    neighbours = [set() for _ in welded.vertices]
    for face in welded.faces:
        for k, a in enumerate(face):
            neighbours[a].add(face[(k + 1) % len(face)])
            neighbours[a].add(face[k - 1])
    verts = list(welded.vertices)
    for _ in range(iterations):
        for lam in (factor, -factor - 0.03):
            verts = [
                _add(v, _scale(_sub(_avg([verts[j] for j in neighbours[i]]),
                                    v), lam)) if neighbours[i] else v
                for i, v in enumerate(verts)]
    return IndexedMesh(
        welded.name, verts, welded.faces,
        uv_layers={k: list(v) for k, v in welded.uv_layers.items()} or None,
        face_materials=list(welded.face_materials),
        material_slots=[s.copy() for s in welded.material_slots])


# --------------------------------------------------------------------------
# signed distance field (numpy scanline sign + sampled distance)
# --------------------------------------------------------------------------
def _triangles(mesh):
    welded = weld(mesh)
    tris = []
    for _fi, tri in welded.triangulate():
        a, b, c = (welded.vertices[i] for i in tri)
        if _polygon_area2([a, b, c]) > 1e-14:
            tris.append((a, b, c))
    if not tris:
        raise MeshOpError(f"mesh {mesh.name!r} has no non-degenerate faces.")
    return welded, tris


# --------------------------------------------------------------------------
# grid sampling + surface nets extraction
# --------------------------------------------------------------------------
def _grid(lo, hi, resolution, voxel_size, what):
    size = [hi[a] - lo[a] for a in range(3)]
    if max(size) <= 0:
        raise MeshOpError(f"{what}: empty bounds {lo}..{hi}.")
    if voxel_size is not None:
        if not isinstance(voxel_size, (int, float)) or voxel_size <= 0:
            raise MeshOpError(
                f"voxel_size must be > 0, got {voxel_size!r}. "
                "Example: voxel_size=0.08 (smaller = finer, slower).")
        step = float(voxel_size)
    else:
        if not isinstance(resolution, int) or isinstance(resolution, bool) \
                or resolution < 8:
            raise MeshOpError(
                f"resolution must be a whole number >= 8, got "
                f"{resolution!r}. Example: resolution=48 (cells along "
                "the longest axis).")
        step = max(size) / resolution
    pad = step * 1.5
    origin = tuple(lo[a] - pad for a in range(3))
    dims = tuple(max(3, int(math.ceil((size[a] + 2 * pad) / step)) + 1)
                 for a in range(3))
    samples = dims[0] * dims[1] * dims[2]
    if samples > _MAX_SAMPLES:
        raise MeshOpError(
            f"{what}: grid {dims} = {samples:,} samples is over the "
            f"{_MAX_SAMPLES:,} cap (cost is cubic). Fix: lower "
            "resolution / raise voxel_size, or shrink the meshes.")
    return origin, step, dims


def _surface_samples(tris, spacing):
    """Dense points on the triangles (barycentric lattice per tri)."""
    import numpy as np
    chunks = []
    for a, b, c in tris:
        longest = max(math.dist(a, b), math.dist(b, c), math.dist(c, a))
        n = min(48, max(1, int(math.ceil(longest / spacing))))
        if n == 1:
            chunks.append(np.array([a, b, c, _avg([a, b, c])]))
            continue
        ii, jj = np.meshgrid(np.arange(n + 1), np.arange(n + 1),
                             indexing="ij")
        keep = (ii + jj) <= n
        u = (ii[keep] / n)[:, None]
        v = (jj[keep] / n)[:, None]
        chunks.append(np.array(a) + u * (np.array(b) - a)
                      + v * (np.array(c) - a))
    samples = np.vstack(chunks)
    if len(samples) > 600_000:            # keep the query bounded
        samples = samples[:: int(math.ceil(len(samples) / 600_000))]
    return samples


def _sample_field(tris, origin, step, dims, cap=None):
    """Signed-distance field on the grid: exact sign, sampled distance.

    Sign: per (y, z) scanline, +x ray crossings against every triangle
    (vectorized), parity fills the row.  Distance: nearest dense
    surface sample (spacing ~0.7 voxel, so the magnitude error near
    the surface is a fraction of a voxel and the zero crossing --
    where surface nets puts the surface -- is barely moved)."""
    try:
        import numpy as np
    except ImportError as exc:
        raise MeshOpError(
            "boolean/remesh need numpy (an Ashen Core dependency); "
            "install numpy, or use subdivide()/weld() which are "
            "stdlib-only") from exc
    nx, ny, nz = dims
    xs = origin[0] + step * np.arange(nx)
    ys = origin[1] + step * np.arange(ny)
    zs = origin[2] + step * np.arange(nz)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
    points = grid.reshape(-1, 3)          # index (i*ny + j)*nz + k
    samples = _surface_samples(tris, step * 0.85)
    cap = cap or step * 4          # magnitude past this changes nothing
    try:                           # (sign is exact; crossing is local)
        from scipy.spatial import cKDTree
        dist = cKDTree(samples).query(
            points, workers=1, distance_upper_bound=cap)[0]
        dist = np.minimum(dist, cap)
    except ImportError:
        dist = np.empty(len(points))
        for start in range(0, len(points), 2048):
            chunk = points[start:start + 2048]
            d2 = ((chunk[:, None, :] - samples[None]) ** 2).sum(-1)
            dist[start:start + 2048] = np.minimum(
                np.sqrt(d2.min(axis=1)), cap)
    # exact sign by scanline crossings (rows perturbed a hair so a ray
    # never runs exactly along a face/edge of an axis-aligned mesh)
    tri = np.array(tris)                  # (T, 3, 3)
    a, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    det = -e1[:, 1] * e2[:, 2] + e1[:, 2] * e2[:, 1]
    ok = np.abs(det) > 1e-12
    a, e1, e2, det = a[ok], e1[ok], e2[ok], det[ok]
    inside = np.zeros((ny, nz, nx), dtype=bool)
    rows_y, rows_z = np.meshgrid(ys + step * 0.00137,
                                 zs + step * 0.00211, indexing="ij")
    row_pts = np.stack([np.full(rows_y.size, origin[0] - step),
                        rows_y.ravel(), rows_z.ravel()], axis=1)
    for start in range(0, len(row_pts), 256):
        rows = row_pts[start:start + 256]
        tvec = rows[:, None, :] - a[None]             # (R, T, 3)
        u = (-tvec[..., 1] * e2[None, :, 2]
             + tvec[..., 2] * e2[None, :, 1]) / det
        v = (tvec[..., 1] * e1[None, :, 2]
             - tvec[..., 2] * e1[None, :, 1]) / det
        qx = tvec[..., 1] * e1[None, :, 2] - tvec[..., 2] * e1[None, :, 1]
        qy = tvec[..., 2] * e1[None, :, 0] - tvec[..., 0] * e1[None, :, 2]
        qz = tvec[..., 0] * e1[None, :, 1] - tvec[..., 1] * e1[None, :, 0]
        t = (e2[None, :, 0] * qx + e2[None, :, 1] * qy
             + e2[None, :, 2] * qz) / det
        valid = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 0)
        for r in range(len(rows)):
            crossings = np.sort(rows[r, 0] + t[r][valid[r]])
            if len(crossings) > 1:        # shared-edge double hits
                keep = np.ones(len(crossings), dtype=bool)
                keep[1:] = np.diff(crossings) > step * 1e-4
                crossings = crossings[keep]
            j, k = divmod(start + r, nz)
            ahead = len(crossings) - np.searchsorted(crossings, xs,
                                                     side="right")
            inside[j, k] = (ahead % 2) == 1
    signed = np.where(inside.transpose(2, 0, 1).reshape(-1), -dist, dist)
    # reorder (i, j, k) -> field index (k*ny + j)*nx + i
    field = signed.reshape(nx, ny, nz).transpose(2, 1, 0).ravel()
    return [float(v) for v in field]


def _surface_nets(field, origin, step, dims, name, slots, slot_fields):
    """Naive surface nets: vertex per mixed cell, quad per crossed edge.

    ``slot_fields`` (optional list of fields) picks each face's material
    slot: the input whose surface the face centroid lies closest to."""
    import numpy as np
    nx, ny, nz = dims
    values = np.asarray(field, dtype=float).reshape(nz, ny, nx)
    inside = values < 0
    # mixed cells: any inside corner and any outside corner
    corners_in = [inside[dk:dk + nz - 1, dj:dj + ny - 1, di:di + nx - 1]
                  for dk in (0, 1) for dj in (0, 1) for di in (0, 1)]
    mixed = np.zeros((nz - 1, ny - 1, nx - 1), dtype=bool)
    any_in = np.zeros_like(mixed)
    any_out = np.zeros_like(mixed)
    for c in corners_in:
        any_in |= c
        any_out |= ~c
    mixed = any_in & any_out
    cell_vertex = {}
    vertices = []
    corner_offsets = [(di, dj, dk) for dk in (0, 1) for dj in (0, 1)
                      for di in (0, 1)]
    for k, j, i in np.argwhere(mixed):
        crossings = []
        for a in range(8):
            ca = corner_offsets[a]
            va = values[k + ca[2], j + ca[1], i + ca[0]]
            for b in range(a + 1, 8):
                cb = corner_offsets[b]
                if sum(abs(ca[t] - cb[t]) for t in range(3)) != 1:
                    continue
                vb = values[k + cb[2], j + cb[1], i + cb[0]]
                if (va < 0) == (vb < 0):
                    continue
                t = va / (va - vb) if va != vb else 0.5
                crossings.append(tuple(
                    origin[t2] + (idx + ca[t2]
                                  + (cb[t2] - ca[t2]) * t) * step
                    for t2, idx in enumerate((i, j, k))))
        cell_vertex[(int(i), int(j), int(k))] = len(vertices)
        vertices.append(_avg(crossings))
    if not vertices:
        raise MeshOpError(
            "the result is empty (no surface in the grid). Fix: check "
            "the meshes actually overlap for intersect/difference, or "
            "raise resolution if the feature is thinner than a voxel.")
    faces = []
    # one quad per sign-changing grid edge, joining its 4 neighbour cells.
    # Base quad order (in the other two axes b, c) has normal sign
    # s = +1 when (axis, b, c) is an even permutation, else -1, along
    # +axis; outward is +axis when p is inside, -axis when p is outside.
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        even = (axis, others[0], others[1]) in ((0, 1, 2), (1, 2, 0),
                                                (2, 0, 1))
        base_sign = 1 if even else -1
        # sign-change edges along this axis, as (k, j, i) of point p
        lo_slices = [slice(None)] * 3
        hi_slices = [slice(None)] * 3
        np_axis = 2 - axis                    # array axes are (z, y, x)
        lo_slices[np_axis] = slice(0, -1)
        hi_slices[np_axis] = slice(1, None)
        crossed = inside[tuple(lo_slices)] != inside[tuple(hi_slices)]
        for k, j, i in np.argwhere(crossed):
            p = [int(i), int(j), int(k)]
            cells = []
            for d1, d2 in ((0, 0), (1, 0), (1, 1), (0, 1)):
                cell = list(p)
                cell[others[0]] -= 1 - d1
                cell[others[1]] -= 1 - d2
                cells.append(tuple(cell))
            if any(c not in cell_vertex for c in cells):
                continue      # edge on grid skin (padding prevents)
            quad = [cell_vertex[c] for c in cells]
            want_sign = 1 if inside[k, j, i] else -1
            if base_sign != want_sign:
                quad.reverse()
            if len(set(quad)) != 4:
                continue
            faces.append(tuple(quad))
    if not faces:
        raise MeshOpError("surface extraction produced no faces.")
    face_materials = [0] * len(faces)
    if slot_fields and len(slots) > 1:
        centres = np.array([_avg([vertices[v] for v in face])
                            for face in faces])
        dists = np.stack([np.abs(_trilinear_many(f, origin, step, dims,
                                                 centres))
                          for f in slot_fields], axis=1)
        face_materials = [int(s) for s in np.argmin(dists, axis=1)]
    # box-projected UVs from the dominant face axis
    lo = tuple(min(v[a] for v in vertices) for a in range(3))
    hi = tuple(max(v[a] for v in vertices) for a in range(3))
    span = [max(hi[a] - lo[a], 1e-9) for a in range(3)]
    uvs = []
    for face in faces:
        pts = [vertices[v] for v in face]
        normal = _cross(_sub(pts[1], pts[0]), _sub(pts[2], pts[0]))
        axis = max(range(3), key=lambda a: abs(normal[a]))
        u_axis, v_axis = [a for a in range(3) if a != axis]
        for p in pts:
            uvs.append(((p[u_axis] - lo[u_axis]) / span[u_axis],
                        (p[v_axis] - lo[v_axis]) / span[v_axis]))
    return IndexedMesh(name, vertices, faces, uv_layers={"UVMap": uvs},
                       face_materials=face_materials,
                       material_slots=slots)


def _trilinear_many(field, origin, step, dims, points):
    import numpy as np
    nx, ny, nz = dims
    values = np.asarray(field, dtype=float).reshape(nz, ny, nx)
    coords = (points - np.array(origin)) / step      # (N, 3) x, y, z
    coords = np.clip(coords, 0, np.array(dims) - 1.001)
    base = np.floor(coords).astype(int)
    frac = coords - base
    total = np.zeros(len(points))
    for dk in (0, 1):
        for dj in (0, 1):
            for di in (0, 1):
                weight = ((frac[:, 0] if di else 1 - frac[:, 0])
                          * (frac[:, 1] if dj else 1 - frac[:, 1])
                          * (frac[:, 2] if dk else 1 - frac[:, 2]))
                total += weight * values[base[:, 2] + dk,
                                         base[:, 1] + dj,
                                         base[:, 0] + di]
    return total


def _require_closed(mesh, what):
    report = manifold_report(mesh)
    if not report["closed"]:
        raise MeshOpError(
            f"{what} {mesh.name!r} is not a closed solid "
            f"({report['boundary_edges']} boundary edges, "
            f"{report['nonmanifold_edges']} non-manifold) -- boolean/"
            "remesh need watertight input or inside/outside is "
            "undefined. Fix: use a solid (cube/sphere/cylinder), or "
            "close the holes first.")


# --------------------------------------------------------------------------
# Boolean + voxel remesh
# --------------------------------------------------------------------------
def boolean(mesh_a, mesh_b, operation="difference", resolution=48,
            voxel_size=None, smooth=0.0, name=None):
    """Boolean union / difference / intersect of two closed meshes.

    Grid-SDF boolean (see module docstring for the honest limits):
    ``resolution`` cells along the longest axis, or ``voxel_size`` in
    world units.  ``smooth`` > 0 blends a union (smooth-min radius,
    world units; union only).  Result keeps both material slots."""
    _check_mesh(mesh_a, "mesh_a")
    _check_mesh(mesh_b, "mesh_b")
    op = str(operation).lower()
    op = {"subtract": "difference", "intersection": "intersect",
          "add": "union"}.get(op, op)
    if op not in BOOLEAN_OPERATIONS:
        raise MeshOpError(
            f"operation must be one of {BOOLEAN_OPERATIONS}, got "
            f"{operation!r}. Example: operation='difference' cuts B "
            "out of A.")
    if smooth and op != "union":
        raise MeshOpError(
            "smooth>0 only blends a union. Fix: operation='union' or "
            "smooth=0.")
    if not isinstance(smooth, (int, float)) or smooth < 0:
        raise MeshOpError(f"smooth must be >= 0, got {smooth!r}.")
    _require_closed(mesh_a, "mesh_a")
    _require_closed(mesh_b, "mesh_b")
    _wa, tris_a = _triangles(mesh_a)
    _wb, tris_b = _triangles(mesh_b)
    lo_a, hi_a = mesh_a.bounds()
    lo_b, hi_b = mesh_b.bounds()
    if op == "intersect":
        lo = tuple(max(lo_a[a], lo_b[a]) for a in range(3))
        hi = tuple(min(hi_a[a], hi_b[a]) for a in range(3))
        if any(hi[a] <= lo[a] for a in range(3)):
            raise MeshOpError(
                "intersect: the meshes' bounds do not overlap, so the "
                "result is empty. Fix: move them together, or use "
                "operation='union'.")
    elif op == "difference":
        lo, hi = lo_a, hi_a           # result is a subset of A
    else:
        lo = tuple(min(lo_a[a], lo_b[a]) for a in range(3))
        hi = tuple(max(hi_a[a], hi_b[a]) for a in range(3))
    origin, step, dims = _grid(lo, hi, resolution, voxel_size, "boolean")
    cap = (float(smooth) + step * 2) if smooth else None
    field_a = _sample_field(tris_a, origin, step, dims, cap=cap)
    field_b = _sample_field(tris_b, origin, step, dims, cap=cap)
    if op == "union" and smooth:
        k = float(smooth)
        field = []
        for va, vb in zip(field_a, field_b):
            h = min(max(0.5 + 0.5 * (vb - va) / k, 0.0), 1.0)
            field.append(vb * (1 - h) + va * h - k * h * (1 - h))
    elif op == "union":
        field = [min(va, vb) for va, vb in zip(field_a, field_b)]
    elif op == "intersect":
        field = [max(va, vb) for va, vb in zip(field_a, field_b)]
    else:
        field = [max(va, -vb) for va, vb in zip(field_a, field_b)]
    slots = [mesh_a.material_slots[0].copy(),
             mesh_b.material_slots[0].copy()]
    return _surface_nets(
        field, origin, step, dims,
        name or f"{mesh_a.name}_{op}_{mesh_b.name}", slots,
        [field_a, field_b])


def remesh(mesh, voxel_size=None, resolution=48, mode="voxel",
           smooth_iterations=0, name=None):
    """Remesh a closed mesh: Blender-style voxel remesh, or cleanup.

    ``mode='voxel'`` rebuilds the surface on a grid (``voxel_size`` in
    world units, else ``resolution`` cells along the longest axis) --
    uniform quads, holes/self-intersections healed, sharp edges
    rounded by ~a voxel, UVs box-projected.  ``mode='cleanup'`` keeps
    the original surface exactly: weld split corners, drop degenerate
    faces (works on open meshes too).  ``smooth_iterations`` applies
    Taubin smoothing after a voxel remesh."""
    _check_mesh(mesh)
    mode = str(mode).lower()
    if mode == "cleanup":
        out = weld(mesh)
        out.name = name or f"{mesh.name}_remeshed"
        return out
    if mode != "voxel":
        raise MeshOpError(
            f"remesh mode must be 'voxel' or 'cleanup', got {mode!r}. "
            "Example: remesh(mesh, voxel_size=0.08).")
    _require_closed(mesh, "mesh")
    _w, tris = _triangles(mesh)
    lo, hi = mesh.bounds()
    origin, step, dims = _grid(lo, hi, resolution, voxel_size, "remesh")
    field = _sample_field(tris, origin, step, dims)
    out = _surface_nets(field, origin, step, dims,
                        name or f"{mesh.name}_remeshed",
                        [mesh.material_slots[0].copy()], None)
    if smooth_iterations:
        out = smooth_mesh(out, iterations=smooth_iterations)
        out.name = name or f"{mesh.name}_remeshed"
    return out


# --------------------------------------------------------------------------
# Subdivision: Catmull-Clark / Loop / Simple
# --------------------------------------------------------------------------
def subdivide(mesh, levels=1, mode="catmull_clark", name=None):
    """Subdivide ``levels`` times (1..4).  Exact topology, UVs kept.

    Catmull-Clark is Blender's default (quads/ngons in, quads out,
    smooth limit surface); Loop is the triangle scheme (ngons are
    fan-triangulated first); Simple splits without moving the surface
    (shape-preserving, for more density).  Boundary edges/vertices use
    the standard boundary rules, so open meshes subdivide too."""
    _check_mesh(mesh)
    mode = str(mode).lower().replace("-", "_").replace(" ", "_")
    mode = {"cc": "catmull_clark", "catmullclark": "catmull_clark",
            "subsurf": "catmull_clark"}.get(mode, mode)
    if mode not in SUBDIVISION_MODES:
        raise MeshOpError(
            f"subdivision mode must be one of {SUBDIVISION_MODES}, got "
            f"{mode!r}. Example: subdivide(mesh, levels=2).")
    if not isinstance(levels, int) or isinstance(levels, bool) \
            or not 1 <= levels <= 4:
        raise MeshOpError(
            f"levels must be a whole number 1..4, got {levels!r} "
            "(each level roughly quadruples faces).")
    out = weld(mesh)
    for _ in range(levels):
        if len(out.faces) * 4 > _MAX_FACES:
            raise MeshOpError(
                f"subdividing {len(out.faces):,} faces again would pass "
                f"the {_MAX_FACES:,}-face cap. Fix: fewer levels.")
        out = {"catmull_clark": _catmull_clark, "loop": _loop,
               "simple": _simple}[mode](out)
    out.name = name or f"{mesh.name}_subdiv"
    return out


def _corner_uvs(mesh):
    """{layer: [[uv per corner] per face]} or {} when no UV layer."""
    layers = {}
    start = 0
    spans = []
    for face in mesh.faces:
        spans.append((start, len(face)))
        start += len(face)
    for layer, uvs in mesh.uv_layers.items():
        layers[layer] = [uvs[s:s + n] for s, n in spans]
    return layers


def _finish(mesh, vertices, faces, face_materials, face_uvs):
    uv_layers = {}
    for layer, per_face in face_uvs.items():
        flat = []
        for corners in per_face:
            flat.extend(corners)
        uv_layers[layer] = flat
    return IndexedMesh(
        mesh.name, vertices, faces, uv_layers=uv_layers or None,
        face_materials=face_materials,
        material_slots=[s.copy() for s in mesh.material_slots])


def _edge_map(mesh):
    """{(a,b) sorted: [(face, corner_index), ...]}"""
    edges = {}
    for fi, face in enumerate(mesh.faces):
        for k, a in enumerate(face):
            b = face[(k + 1) % len(face)]
            edges.setdefault((min(a, b), max(a, b)), []).append((fi, k))
    return edges


def _catmull_clark(mesh):
    verts, faces = mesh.vertices, mesh.faces
    face_pts = [_avg([verts[i] for i in f]) for f in faces]
    edges = _edge_map(mesh)
    edge_pts, edge_index = {}, {}
    new_verts = []
    # vertex points first (indices 0..V-1 keep their identity)
    vert_faces = [[] for _ in verts]
    vert_edges = [[] for _ in verts]
    for fi, face in enumerate(faces):
        for v in face:
            vert_faces[v].append(fi)
    for (a, b), uses in edges.items():
        vert_edges[a].append((a, b))
        vert_edges[b].append((a, b))
        if len(uses) == 1:                       # boundary edge
            edge_pts[(a, b)] = _avg([verts[a], verts[b]])
        else:
            edge_pts[(a, b)] = _avg([verts[a], verts[b]] +
                                    [face_pts[fi] for fi, _k in uses])
    for v, point in enumerate(verts):
        boundary = [e for e in vert_edges[v] if len(edges[e]) == 1]
        if len(boundary) == 2:
            others = [e[0] if e[1] == v else e[1] for e in boundary]
            new_verts.append(_scale(
                _add(_scale(point, 6), _add(verts[others[0]],
                                            verts[others[1]])), 1 / 8))
        elif boundary:                            # corner: keep put
            new_verts.append(point)
        else:
            n = len(vert_faces[v])
            f_avg = _avg([face_pts[fi] for fi in vert_faces[v]])
            r_avg = _avg([_avg([verts[e[0]], verts[e[1]]])
                          for e in vert_edges[v]])
            new_verts.append(_scale(
                _add(_add(f_avg, _scale(r_avg, 2)),
                     _scale(point, n - 3)), 1 / n))
    face_index = {}
    for fi, pt in enumerate(face_pts):
        face_index[fi] = len(new_verts)
        new_verts.append(pt)
    for edge, pt in edge_pts.items():
        edge_index[edge] = len(new_verts)
        new_verts.append(pt)
    layers = _corner_uvs(mesh)
    new_faces, new_mats = [], []
    new_uvs = {layer: [] for layer in layers}
    for fi, face in enumerate(faces):
        n = len(face)
        for k, v in enumerate(face):
            prev_v, next_v = face[k - 1], face[(k + 1) % n]
            e_prev = (min(prev_v, v), max(prev_v, v))
            e_next = (min(v, next_v), max(v, next_v))
            new_faces.append((v, edge_index[e_next], face_index[fi],
                              edge_index[e_prev]))
            new_mats.append(mesh.face_materials[fi])
            for layer, per_face in layers.items():
                uv = per_face[fi]
                face_uv = _avg2(uv)
                new_uvs[layer].append([
                    uv[k],
                    _avg2([uv[k], uv[(k + 1) % n]]),
                    face_uv,
                    _avg2([uv[k], uv[k - 1]])])
    return _finish(mesh, new_verts, new_faces, new_mats, new_uvs)


def _avg2(points):
    return (sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points))


def _triangulated(mesh):
    faces, mats, layers = [], [], _corner_uvs(mesh)
    new_uvs = {layer: [] for layer in layers}
    for fi, face in enumerate(mesh.faces):
        for k in range(1, len(face) - 1):
            faces.append((face[0], face[k], face[k + 1]))
            mats.append(mesh.face_materials[fi])
            for layer, per_face in layers.items():
                uv = per_face[fi]
                new_uvs[layer].append([uv[0], uv[k], uv[k + 1]])
    return _finish(mesh, list(mesh.vertices), faces, mats, new_uvs)


def _loop(mesh):
    if any(len(f) != 3 for f in mesh.faces):
        mesh = _triangulated(mesh)
    verts, faces = mesh.vertices, mesh.faces
    edges = _edge_map(mesh)
    edge_index, new_verts = {}, []
    vert_neighbours = [set() for _ in verts]
    boundary_neighbours = [[] for _ in verts]
    for (a, b), uses in edges.items():
        vert_neighbours[a].add(b)
        vert_neighbours[b].add(a)
        if len(uses) == 1:
            boundary_neighbours[a].append(b)
            boundary_neighbours[b].append(a)
    for v, point in enumerate(verts):
        if len(boundary_neighbours[v]) == 2:
            b1, b2 = boundary_neighbours[v]
            new_verts.append(_add(_scale(point, 0.75),
                                  _scale(_add(verts[b1], verts[b2]),
                                         0.125)))
        elif boundary_neighbours[v]:
            new_verts.append(point)
        else:
            n = len(vert_neighbours[v])
            beta = 3 / 16 if n == 3 else 3 / (8 * n)
            new_verts.append(_add(
                _scale(point, 1 - n * beta),
                _scale(_avg([verts[j] for j in vert_neighbours[v]]),
                       n * beta)))
    for (a, b), uses in edges.items():
        if len(uses) == 1:
            pt = _avg([verts[a], verts[b]])
        else:
            opposite = []
            for fi, k in uses:
                face = faces[fi]
                opposite.append(face[(k + 2) % 3])
            pt = _add(_scale(_add(verts[a], verts[b]), 3 / 8),
                      _scale(_add(verts[opposite[0]],
                                  verts[opposite[1]]), 1 / 8))
        edge_index[(a, b)] = len(new_verts)
        new_verts.append(pt)
    layers = _corner_uvs(mesh)
    new_faces, new_mats = [], []
    new_uvs = {layer: [] for layer in layers}
    for fi, (a, b, c) in enumerate(faces):
        ab = edge_index[(min(a, b), max(a, b))]
        bc = edge_index[(min(b, c), max(b, c))]
        ca = edge_index[(min(c, a), max(c, a))]
        children = [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        new_faces.extend(children)
        new_mats.extend([mesh.face_materials[fi]] * 4)
        for layer, per_face in layers.items():
            ua, ub, uc = per_face[fi]
            uab, ubc, uca = _avg2([ua, ub]), _avg2([ub, uc]), \
                _avg2([uc, ua])
            new_uvs[layer].extend([[ua, uab, uca], [ub, ubc, uab],
                                   [uc, uca, ubc], [uab, ubc, uca]])
    return _finish(mesh, new_verts, new_faces, new_mats, new_uvs)


def _simple(mesh):
    verts, faces = mesh.vertices, mesh.faces
    edges = _edge_map(mesh)
    new_verts = list(verts)
    edge_index = {}
    for a, b in edges:
        edge_index[(a, b)] = len(new_verts)
        new_verts.append(_avg([verts[a], verts[b]]))
    layers = _corner_uvs(mesh)
    new_faces, new_mats = [], []
    new_uvs = {layer: [] for layer in layers}

    def mid(a, b):
        return edge_index[(min(a, b), max(a, b))]

    for fi, face in enumerate(faces):
        n = len(face)
        if n == 3:
            a, b, c = face
            children = [(a, mid(a, b), mid(c, a)),
                        (b, mid(b, c), mid(a, b)),
                        (c, mid(c, a), mid(b, c)),
                        (mid(a, b), mid(b, c), mid(c, a))]
            uv_children = None
            if layers:
                for layer, per_face in layers.items():
                    ua, ub, uc = per_face[fi]
                    uab, ubc, uca = (_avg2([ua, ub]), _avg2([ub, uc]),
                                     _avg2([uc, ua]))
                    uv_children = [[ua, uab, uca], [ub, ubc, uab],
                                   [uc, uca, ubc], [uab, ubc, uca]]
                    new_uvs[layer].extend(uv_children)
            new_faces.extend(children)
            new_mats.extend([mesh.face_materials[fi]] * 4)
        elif n == 4:
            centre = len(new_verts)
            new_verts.append(_avg([verts[i] for i in face]))
            for k, v in enumerate(face):
                nxt = face[(k + 1) % 4]
                prv = face[k - 1]
                new_faces.append((v, mid(v, nxt), centre, mid(prv, v)))
                new_mats.append(mesh.face_materials[fi])
                for layer, per_face in layers.items():
                    uv = per_face[fi]
                    new_uvs[layer].append([
                        uv[k], _avg2([uv[k], uv[(k + 1) % 4]]),
                        _avg2(uv), _avg2([uv[k], uv[k - 1]])])
        else:                                     # ngon: quads to centre
            centre = len(new_verts)
            new_verts.append(_avg([verts[i] for i in face]))
            for k, v in enumerate(face):
                nxt = face[(k + 1) % n]
                prv = face[k - 1]
                new_faces.append((v, mid(v, nxt), centre, mid(prv, v)))
                new_mats.append(mesh.face_materials[fi])
                for layer, per_face in layers.items():
                    uv = per_face[fi]
                    new_uvs[layer].append([
                        uv[k], _avg2([uv[k], uv[(k + 1) % n]]),
                        _avg2(uv), _avg2([uv[k], uv[k - 1]])])
    return _finish(mesh, new_verts, new_faces, new_mats, new_uvs)


# ================================================================ breadth
# Blender mesh breadth: edit ops, modifiers-lite, deform, UV projection.
# Every op returns a new IndexedMesh; inputs are never mutated.

def _rebuild(mesh, vertices, faces, face_materials=None, name=None,
             uv_layers=None, keep_uv=True):
    if face_materials is None:
        face_materials = [0] * len(faces)
    if uv_layers is None and keep_uv and len(faces) == len(mesh.faces) \
            and [len(f) for f in faces] == [len(f) for f in mesh.faces]:
        uv_layers = {k: list(v) for k, v in mesh.uv_layers.items()} or None
    attrs = None
    if len(vertices) == len(mesh.vertices) and len(faces) == len(mesh.faces):
        import copy as _copy
        attrs = _copy.deepcopy(mesh.attributes)
    return IndexedMesh(name or mesh.name, vertices, faces,
                       uv_layers=uv_layers, face_materials=face_materials,
                       material_slots=[s.copy() for s in mesh.material_slots],
                       attributes=attrs)


def _fnum(v, what, lo=None, strict=False):
    if not isinstance(v, (int, float)) or isinstance(v, bool) \
            or not math.isfinite(v) or (lo is not None and (v <= lo if strict else v < lo)):
        raise MeshOpError(f"{what} must be a finite number"
                          f"{' > ' + str(lo) if strict else ''}, got {v!r}")
    return float(v)


def _v3(v, what):
    try:
        out = tuple(float(x) for x in v)
    except (TypeError, ValueError):
        raise MeshOpError(f"{what} must be 3 numbers, got {v!r}") from None
    if len(out) != 3 or not all(math.isfinite(x) for x in out):
        raise MeshOpError(f"{what} must be 3 finite numbers, got {v!r}")
    return out


def face_centers(mesh):
    """Area-weighted centre of each face (fan triangles)."""
    _check_mesh(mesh)
    out = []
    for face in mesh.faces:
        pts = [mesh.vertices[i] for i in face]
        out.append(_avg(pts))
    return out


def face_normals(mesh):
    """Unit Newell normal per face."""
    _check_mesh(mesh)
    return [mesh.face_normal(i) for i in range(len(mesh.faces))]


def face_areas(mesh):
    _check_mesh(mesh)
    areas = [0.0] * len(mesh.faces)
    for fi, tri in mesh.triangulate():
        a, b, c = (mesh.vertices[i] for i in tri)
        areas[fi] += 0.5 * _polygon_area2([a, b, c])
    return areas


def vertex_normals(mesh):
    """Area-weighted smooth vertex normals (welded topology)."""
    welded = weld(_check_mesh(mesh))
    acc = [[0.0, 0.0, 0.0] for _ in welded.vertices]
    for fi, tri in welded.triangulate():
        a, b, c = (welded.vertices[i] for i in tri)
        n = _cross(_sub(b, a), _sub(c, a))
        for i in tri:
            for k in range(3):
                acc[i][k] += n[k]
    out = []
    for n in acc:
        l = math.sqrt(_dot(n, n))
        out.append(tuple(x / l for x in n) if l > 1e-14 else (0.0, 0.0, 1.0))
    return out


def mesh_centroid(mesh):
    """Volume centroid for closed meshes; surface centroid otherwise."""
    _check_mesh(mesh)
    vol, acc = 0.0, [0.0, 0.0, 0.0]
    for _fi, tri in mesh.triangulate():
        a, b, c = (mesh.vertices[i] for i in tri)
        v = _dot(a, _cross(b, c)) / 6.0
        vol += v
        for k in range(3):
            acc[k] += v * (a[k] + b[k] + c[k]) / 4.0
    if abs(vol) > 1e-14 and is_closed(mesh):
        return tuple(x / vol for x in acc)
    centers, areas = face_centers(mesh), face_areas(mesh)
    total = sum(areas) or 1.0
    return tuple(sum(c[k] * a for c, a in zip(centers, areas)) / total
                 for k in range(3))


def mesh_bounds_size(mesh):
    lo, hi = _check_mesh(mesh).bounds()
    return tuple(hi[i] - lo[i] for i in range(3))


def edge_length_stats(mesh):
    """{edges, min, max, mean} over welded unique edges."""
    welded = weld(_check_mesh(mesh))
    edges = set()
    for face in welded.faces:
        for k, a in enumerate(face):
            b = face[(k + 1) % len(face)]
            edges.add((min(a, b), max(a, b)))
    lens = [math.dist(welded.vertices[a], welded.vertices[b]) for a, b in edges]
    return {"edges": len(lens), "min": min(lens), "max": max(lens),
            "mean": sum(lens) / len(lens)}


def triangulate_mesh(mesh, name=None):
    """All faces -> triangles (fan), materials/UVs carried per corner."""
    _check_mesh(mesh)
    faces, mats = [], []
    uv = {k: [] for k in mesh.uv_layers}
    starts, s = [], 0
    for f in mesh.faces:
        starts.append(s); s += len(f)
    for fi, face in enumerate(mesh.faces):
        for k in range(1, len(face) - 1):
            faces.append((face[0], face[k], face[k + 1]))
            mats.append(mesh.face_materials[fi])
            for layer, vals in mesh.uv_layers.items():
                base = starts[fi]
                uv[layer] += [vals[base], vals[base + k], vals[base + k + 1]]
    return _rebuild(mesh, list(mesh.vertices), faces, mats, name,
                    uv or None, keep_uv=False)


def flip_faces(mesh, name=None):
    """Reverse winding (inside-out <-> outside-in); UV corners follow."""
    _check_mesh(mesh)
    faces = [tuple(reversed(f)) for f in mesh.faces]
    uv = {}
    for layer, vals in mesh.uv_layers.items():
        out, s = [], 0
        for f in mesh.faces:
            out += list(reversed(vals[s:s + len(f)])); s += len(f)
        uv[layer] = out
    return _rebuild(mesh, list(mesh.vertices), faces,
                    list(mesh.face_materials), name, uv or None, keep_uv=False)


def recalculate_outside(mesh, name=None):
    """Flip a closed mesh so signed volume is positive (normals out)."""
    _check_mesh(mesh)
    if not is_closed(mesh):
        raise MeshOpError("recalculate_outside needs a closed mesh; "
                          "open meshes have no inside -- use flip_faces")
    return flip_faces(mesh, name) if mesh_volume(mesh) < 0 else \
        _rebuild(mesh, list(mesh.vertices), list(mesh.faces),
                 list(mesh.face_materials), name)


def transform_mesh(mesh, translate=(0, 0, 0), scale=1.0,
                   rotation_degrees=(0, 0, 0), pivot=(0, 0, 0), name=None):
    """Translate/scale/rotate (XYZ Euler degrees) about a pivot.

    A negative-determinant scale flips winding back, so normals stay out.
    """
    _check_mesh(mesh)
    t, piv = _v3(translate, "translate"), _v3(pivot, "pivot")
    sc = (float(scale),) * 3 if isinstance(scale, (int, float)) \
        else _v3(scale, "scale")
    if any(s == 0 for s in sc):
        raise MeshOpError("transform_mesh scale must be non-zero per axis")
    rx, ry, rz = (math.radians(a) for a in _v3(rotation_degrees, "rotation"))
    def rot(p):
        x, y, z = p
        y, z = y * math.cos(rx) - z * math.sin(rx), y * math.sin(rx) + z * math.cos(rx)
        x, z = x * math.cos(ry) + z * math.sin(ry), -x * math.sin(ry) + z * math.cos(ry)
        x, y = x * math.cos(rz) - y * math.sin(rz), x * math.sin(rz) + y * math.cos(rz)
        return (x, y, z)
    verts = []
    for v in mesh.vertices:
        p = tuple((v[i] - piv[i]) * sc[i] for i in range(3))
        p = rot(p)
        verts.append(tuple(piv[i] + p[i] + t[i] for i in range(3)))
    faces = [tuple(reversed(f)) if sc[0] * sc[1] * sc[2] < 0 else f
             for f in mesh.faces]
    out = _rebuild(mesh, verts, faces, list(mesh.face_materials), name,
                   keep_uv=False)
    if mesh.uv_layers:
        # corner order changed only under mirror; rebuild UVs to match
        if sc[0] * sc[1] * sc[2] < 0:
            uv = {}
            for layer, vals in mesh.uv_layers.items():
                lst, s = [], 0
                for f in mesh.faces:
                    lst += list(reversed(vals[s:s + len(f)])); s += len(f)
                uv[layer] = lst
            out.uv_layers = uv
        else:
            out.uv_layers = {k: list(v) for k, v in mesh.uv_layers.items()}
        out.active_uv = next(iter(out.uv_layers), None)
    return out


def join_meshes(meshes, name="Joined"):
    """Merge meshes into one (slots deduplicated by material repr)."""
    meshes = [_check_mesh(m) for m in meshes]
    if not meshes:
        raise MeshOpError("join_meshes needs at least one mesh")
    verts, faces, mats, slots, slot_keys = [], [], [], [], {}
    uv_names = set.intersection(*(set(m.uv_layers) for m in meshes)) \
        if all(m.uv_layers for m in meshes) else set()
    uv = {n: [] for n in uv_names}
    for m in meshes:
        off = len(verts); verts += m.vertices
        faces += [tuple(i + off for i in f) for f in m.faces]
        remap = []
        for slot in m.material_slots:
            key = repr(sorted(slot.material.items()))
            if key not in slot_keys:
                slot_keys[key] = len(slots); slots.append(slot.copy())
            remap.append(slot_keys[key])
        mats += [remap[s] for s in m.face_materials]
        for n in uv_names:
            uv[n] += m.uv_layers[n]
    return IndexedMesh(name, verts, faces, uv_layers=uv or None,
                       face_materials=mats, material_slots=slots)


def separate_loose_parts(mesh):
    """Split into connected components (welded), largest first."""
    welded = weld(_check_mesh(mesh))
    parent = list(range(len(welded.vertices)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for face in welded.faces:
        for i in face[1:]:
            parent[find(i)] = find(face[0])
    groups = {}
    for fi, face in enumerate(welded.faces):
        groups.setdefault(find(face[0]), []).append(fi)
    parts = []
    for fis in sorted(groups.values(), key=len, reverse=True):
        used = sorted({i for fi in fis for i in welded.faces[fi]})
        remap = {o: n for n, o in enumerate(used)}
        parts.append(_rebuild(
            welded, [welded.vertices[i] for i in used],
            [tuple(remap[i] for i in welded.faces[fi]) for fi in fis],
            [welded.face_materials[fi] for fi in fis],
            name=f"{mesh.name}.{len(parts)}", keep_uv=False))
    return parts


def separate_by_material(mesh):
    """One mesh per used material slot: {slot_index: mesh}."""
    _check_mesh(mesh)
    out = {}
    for slot in sorted(set(mesh.face_materials)):
        fis = [i for i, s in enumerate(mesh.face_materials) if s == slot]
        used = sorted({i for fi in fis for i in mesh.faces[fi]})
        remap = {o: n for n, o in enumerate(used)}
        out[slot] = _rebuild(
            mesh, [mesh.vertices[i] for i in used],
            [tuple(remap[i] for i in mesh.faces[fi]) for fi in fis],
            [0] * len(fis), name=f"{mesh.name}.slot{slot}", keep_uv=False)
        out[slot].material_slots = [mesh.material_slots[slot].copy()]
    return out


def delete_faces(mesh, predicate, name=None):
    """Keep faces where predicate(face_index, center, normal) is False."""
    _check_mesh(mesh)
    centers, normals = face_centers(mesh), face_normals(mesh)
    fis = [i for i in range(len(mesh.faces))
           if not predicate(i, centers[i], normals[i])]
    if not fis:
        raise MeshOpError("delete_faces removed every face; loosen the predicate")
    used = sorted({i for fi in fis for i in mesh.faces[fi]})
    remap = {o: n for n, o in enumerate(used)}
    return _rebuild(mesh, [mesh.vertices[i] for i in used],
                    [tuple(remap[i] for i in mesh.faces[fi]) for fi in fis],
                    [mesh.face_materials[fi] for fi in fis], name,
                    keep_uv=False)


def decimate_mesh(mesh, cell_size=0.1, name=None):
    """Vertex-clustering decimation (Blender Decimate 'collapse'-lite).

    Vertices in one grid cell merge to their centroid; degenerate and
    duplicate faces drop.  Fast and watertightness is NOT promised.
    """
    cell = _fnum(cell_size, "cell_size", 0.0, strict=True)
    welded = weld(_check_mesh(mesh))
    cells, remap = {}, []
    for v in welded.vertices:
        key = tuple(math.floor(c / cell) for c in v)
        if key not in cells:
            cells[key] = [len(cells), []]
        cells[key][1].append(v)
        remap.append(cells[key][0])
    verts = [_avg(members) for _i, members in
             sorted(cells.values(), key=lambda e: e[0])]
    faces, mats, seen = [], [], set()
    for fi, face in enumerate(welded.faces):
        nf = []
        for i in face:
            if not nf or nf[-1] != remap[i]:
                nf.append(remap[i])
        if len(nf) > 1 and nf[0] == nf[-1]:
            nf.pop()
        if len(set(nf)) < 3:
            continue
        key = frozenset(nf)
        if key in seen:
            continue
        seen.add(key); faces.append(tuple(nf))
        mats.append(welded.face_materials[fi])
    if not faces:
        raise MeshOpError("decimate_mesh left no faces; use a smaller cell_size")
    used = sorted({i for f in faces for i in f})
    compact = {o: n for n, o in enumerate(used)}
    return _rebuild(welded, [verts[i] for i in used],
                    [tuple(compact[i] for i in f) for f in faces], mats,
                    name, keep_uv=False)


def solidify_mesh(mesh, thickness=0.05, name=None):
    """Give an open surface thickness: offset shell + boundary walls.

    Closed input gets an inner shell (hollow solid).  Offset follows
    smooth vertex normals; sharp corners may self-intersect if
    thickness exceeds local feature size (same caveat as Blender).
    """
    t = _fnum(thickness, "thickness", 0.0, strict=True)
    welded = weld(_check_mesh(mesh))
    normals = vertex_normals(welded)
    inner = [_sub(v, _scale(n, t)) for v, n in zip(welded.vertices, normals)]
    off = len(welded.vertices)
    verts = list(welded.vertices) + inner
    faces = list(welded.faces) + [tuple(reversed(tuple(i + off for i in f)))
                                  for f in welded.faces]
    mats = list(welded.face_materials) * 2
    edge_count = {}
    for face in welded.faces:
        for k, a in enumerate(face):
            b = face[(k + 1) % len(face)]
            edge_count.setdefault((min(a, b), max(a, b)), []).append((a, b))
    for (a, b), dirs in edge_count.items():
        if len(dirs) == 1:                      # boundary wall
            x, y = dirs[0]
            faces.append((x, x + off, y + off, y))
            mats.append(0)
    return _rebuild(welded, verts, faces, mats, name, keep_uv=False)


def mirror_mesh(mesh, axis="x", plane=0.0, merge=True, name=None):
    """Mirror across an axis plane; merge=True joins original + copy."""
    _check_mesh(mesh)
    if axis not in "xyz":
        raise MeshOpError(f"mirror axis must be x/y/z, got {axis!r}")
    i = "xyz".index(axis)
    plane = _fnum(plane, "plane")
    scale = [1.0, 1.0, 1.0]; scale[i] = -1.0
    pivot = [0.0, 0.0, 0.0]; pivot[i] = plane
    mirrored = transform_mesh(mesh, scale=tuple(scale), pivot=tuple(pivot))
    if not merge:
        return mirrored
    return weld(join_meshes([mesh, mirrored], name or mesh.name),
                tolerance=1e-6)


def array_mesh(mesh, count=3, offset=(1.0, 0, 0), name=None):
    """Linear array modifier: ``count`` copies stepped by ``offset``."""
    _check_mesh(mesh)
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise MeshOpError(f"array count must be a whole number >= 1, got {count!r}")
    off = _v3(offset, "offset")
    copies = [transform_mesh(mesh, translate=tuple(off[k] * i for k in range(3)))
              for i in range(count)]
    return join_meshes(copies, name or f"{mesh.name}Array")


def radial_array_mesh(mesh, count=8, center=(0, 0, 0), axis="z",
                      angle_degrees=360.0, name=None):
    """Radial array: copies rotated about an axis through ``center``."""
    _check_mesh(mesh)
    if not isinstance(count, int) or count < 1:
        raise MeshOpError(f"radial count must be >= 1, got {count!r}")
    if axis not in "xyz":
        raise MeshOpError(f"radial axis must be x/y/z, got {axis!r}")
    full = abs(abs(angle_degrees) - 360.0) < 1e-9
    step = angle_degrees / count if full else \
        (angle_degrees / (count - 1) if count > 1 else 0.0)
    copies = []
    for i in range(count):
        rot = [0.0, 0.0, 0.0]; rot["xyz".index(axis)] = step * i
        copies.append(transform_mesh(mesh, rotation_degrees=tuple(rot),
                                     pivot=_v3(center, "center")))
    return join_meshes(copies, name or f"{mesh.name}Radial")


def screw_mesh(mesh, angle_degrees=360.0, steps=16, axis="z",
               center=(0, 0, 0), rise=0.0, name=None):
    """Screw modifier-lite: sweep copies around an axis, joining steps.

    Vertices are revolved in ``steps`` increments (profile = the mesh's
    vertices/edges as a wire); faces connect consecutive rings per edge.
    Best on flat profiles in a plane containing the axis.
    """
    _check_mesh(mesh)
    if axis not in "xyz":
        raise MeshOpError(f"screw axis must be x/y/z, got {axis!r}")
    if not isinstance(steps, int) or steps < 1:
        raise MeshOpError(f"screw steps must be >= 1, got {steps!r}")
    welded = weld(mesh)
    edges = set()
    for face in welded.faces:
        for k, a in enumerate(face):
            b = face[(k + 1) % len(face)]
            edges.add((min(a, b), max(a, b)))
    full = abs(abs(angle_degrees) - 360.0) < 1e-9
    rings = steps if full else steps + 1
    verts = []
    for s in range(rings):
        rot = [0.0, 0.0, 0.0]
        rot["xyz".index(axis)] = angle_degrees * s / steps
        moved = transform_mesh(welded, rotation_degrees=tuple(rot),
                               pivot=_v3(center, "center"),
                               translate=tuple(rise * s / steps
                                               if k == "xyz".index(axis) else 0.0
                                               for k in range(3)))
        verts += moved.vertices
    nv, faces = len(welded.vertices), []
    for s in range(steps):
        r0, r1 = s * nv, ((s + 1) % rings) * nv
        for a, b in sorted(edges):
            faces.append((r0 + a, r0 + b, r1 + b, r1 + a))
    faces = [f for f in faces if len(set(f)) == 4]
    if not faces:
        raise MeshOpError("screw_mesh produced no faces; check the profile")
    return _rebuild(welded, verts, faces, [0] * len(faces), name, keep_uv=False)


def deform_mesh(mesh, kind="twist", amount=0.5, axis="z", center=(0, 0, 0),
                name=None):
    """Simple-deform modifier: twist / bend / taper / stretch along axis.

    ``amount``: twist radians per metre, bend radians total-ish scale,
    taper/stretch factor at the far end.  Position along ``axis`` is
    normalised over the mesh bounds.
    """
    _check_mesh(mesh)
    if kind not in ("twist", "bend", "taper", "stretch"):
        raise MeshOpError(f"deform kind must be twist/bend/taper/stretch, got {kind!r}")
    if axis not in "xyz":
        raise MeshOpError(f"deform axis must be x/y/z, got {axis!r}")
    amount = _fnum(amount, "amount")
    ai = "xyz".index(axis)
    others = [i for i in range(3) if i != ai]
    lo, hi = mesh.bounds()
    span = (hi[ai] - lo[ai]) or 1.0
    c = _v3(center, "center")
    verts = []
    for v in mesh.vertices:
        f = (v[ai] - lo[ai]) / span
        p = list(v)
        if kind == "twist":
            ang = amount * (v[ai] - c[ai])
            x, y = v[others[0]] - c[others[0]], v[others[1]] - c[others[1]]
            p[others[0]] = c[others[0]] + x * math.cos(ang) - y * math.sin(ang)
            p[others[1]] = c[others[1]] + x * math.sin(ang) + y * math.cos(ang)
        elif kind == "bend":
            ang = amount * f
            r = span / amount if amount else 0.0
            if amount:
                p[ai] = lo[ai] + math.sin(ang) * (r + (v[others[0]] - c[others[0]]))
                p[others[0]] = c[others[0]] + (math.cos(ang) - 1) * r \
                    + math.cos(ang) * (v[others[0]] - c[others[0]])
        elif kind == "taper":
            s = 1.0 + (amount - 1.0) * f
            for o in others:
                p[o] = c[o] + (v[o] - c[o]) * s
        else:                                   # stretch
            p[ai] = c[ai] + (v[ai] - c[ai]) * (1.0 + amount * f)
        verts.append(tuple(p))
    return _rebuild(mesh, verts, list(mesh.faces),
                    list(mesh.face_materials), name)


def displace_mesh(mesh, amount=0.05, fn=None, name=None):
    """Displace along smooth normals: amount * fn(pos, normal, index)."""
    _check_mesh(mesh)
    amount = _fnum(amount, "amount")
    welded = weld(mesh)
    normals = vertex_normals(welded)
    if fn is None:
        fn = lambda p, n, i: math.sin(6 * p[0]) * math.cos(6 * p[1])
    verts = [_add(v, _scale(n, amount * float(fn(v, n, i))))
             for i, (v, n) in enumerate(zip(welded.vertices, normals))]
    return _rebuild(welded, verts, list(welded.faces),
                    list(welded.face_materials), name, keep_uv=False)


def box_project_uv(mesh, scale=1.0, layer="UVMap", name=None):
    """Box-projected UVs (dominant face axis), ``scale`` = metres/tile."""
    _check_mesh(mesh)
    scale = _fnum(scale, "scale", 0.0, strict=True)
    normals = face_normals(mesh)
    uvs = []
    for fi, face in enumerate(mesh.faces):
        n = normals[fi]
        drop = max(range(3), key=lambda i: abs(n[i]))
        axes = [i for i in range(3) if i != drop]
        for vi in face:
            v = mesh.vertices[vi]
            uvs.append((v[axes[0]] / scale, v[axes[1]] / scale))
    out = _rebuild(mesh, list(mesh.vertices), list(mesh.faces),
                   list(mesh.face_materials), name, keep_uv=False)
    out.uv_layers = {layer: uvs}; out.active_uv = layer
    return out


def planar_uv(mesh, axis="z", layer="UVMap", name=None):
    """Planar UV projection dropping ``axis``, normalised to bounds."""
    _check_mesh(mesh)
    if axis not in "xyz":
        raise MeshOpError(f"planar_uv axis must be x/y/z, got {axis!r}")
    axes = [i for i in range(3) if i != "xyz".index(axis)]
    lo, hi = mesh.bounds()
    uvs = []
    for face in mesh.faces:
        for vi in face:
            v = mesh.vertices[vi]
            uvs.append(tuple((v[a] - lo[a]) / ((hi[a] - lo[a]) or 1.0)
                             for a in axes))
    out = _rebuild(mesh, list(mesh.vertices), list(mesh.faces),
                   list(mesh.face_materials), name, keep_uv=False)
    out.uv_layers = {layer: uvs}; out.active_uv = layer
    return out


def assign_material(mesh, slot=0, predicate=None, name=None):
    """Set face material slot (all faces, or predicate(i,center,normal))."""
    _check_mesh(mesh)
    if not isinstance(slot, int) or not 0 <= slot < len(mesh.material_slots):
        raise MeshOpError(f"slot must be 0..{len(mesh.material_slots) - 1}, got {slot!r}")
    centers, normals = face_centers(mesh), face_normals(mesh)
    mats = [slot if predicate is None or predicate(i, centers[i], normals[i])
            else mesh.face_materials[i] for i in range(len(mesh.faces))]
    return _rebuild(mesh, list(mesh.vertices), list(mesh.faces), mats, name)


def breadth_selftest():
    """Embedded proof on a unit cube + plane (scene_graph primitives)."""
    from .scene_graph import box_mesh, plane_mesh, sphere_mesh
    checks = []
    def ok(name, cond):
        checks.append(name)
        if not cond:
            raise MeshOpError(f"breadth_selftest failed: {name}")
    cube = transform_mesh(box_mesh("Cube", size=(1, 1, 1)), translate=(0, 0, -0.5))
    ok("centroid", math.dist(mesh_centroid(cube), (0, 0, 0)) < 1e-9)
    ok("size", mesh_bounds_size(cube) == (1.0, 1.0, 1.0))
    ok("areas", abs(sum(face_areas(cube)) - 6) < 1e-9)
    ok("normals", all(abs(math.sqrt(_dot(n, n)) - 1) < 1e-9
                      for n in vertex_normals(cube)))
    ok("edges", edge_length_stats(cube)["edges"] == 12)
    tri = triangulate_mesh(cube)
    ok("triangulate", len(tri.faces) == 12)
    ok("flip", mesh_volume(flip_faces(cube)) < 0)
    ok("recalc", mesh_volume(recalculate_outside(flip_faces(cube))) > 0)
    ok("transform_mirror_volume",
       mesh_volume(transform_mesh(cube, scale=(-1, 1, 1))) > 0)
    two = join_meshes([cube, transform_mesh(cube, translate=(3, 0, 0))])
    ok("join_separate", len(separate_loose_parts(two)) == 2)
    ok("by_material", len(separate_by_material(
        assign_material(cube, 0, lambda i, c, n: c[2] > 0))) >= 1)
    ok("delete", len(delete_faces(cube, lambda i, c, n: n[2] > 0.9).faces) == 5)
    ball = sphere_mesh("Ball", radius=1, segments=24, rings=16)
    dec = decimate_mesh(ball, cell_size=0.35)
    ok("decimate", len(dec.faces) < len(ball.faces) // 2)
    solid = solidify_mesh(plane_mesh("P", size=(2, 2)), thickness=0.1)
    ok("solidify_closed", is_closed(solid) and mesh_volume(solid) > 0.3)
    mir = mirror_mesh(transform_mesh(cube, translate=(0.5, 0, 0)), axis="x")
    ok("mirror", abs(mesh_volume(mir) - 2.0) < 0.01)
    ok("array", len(array_mesh(cube, 3, (2, 0, 0)).faces) == 18)
    ok("radial", len(radial_array_mesh(
        transform_mesh(cube, translate=(2, 0, 0)), 4).faces) == 24)
    profile = plane_mesh("Prof", size=(1, 1))
    profile = transform_mesh(profile, rotation_degrees=(90, 0, 0),
                             translate=(1, 0, 0.5))
    ok("screw", len(screw_mesh(profile, steps=12).faces) > 20)
    ok("twist", mesh_bounds_size(deform_mesh(cube, "twist", 1.0))[2] == 1.0)
    ok("taper", mesh_bounds_size(deform_mesh(cube, "taper", 0.5))[0] <= 1.0)
    ok("bend", len(deform_mesh(cube, "bend", 0.8).faces) == 6)
    ok("displace", mesh_area(displace_mesh(ball, 0.05)) != mesh_area(ball))
    ok("box_uv", len(box_project_uv(cube).uv_layers["UVMap"]) == cube.corner_count)
    ok("planar_uv", all(0 <= u <= 1 and 0 <= v <= 1
                        for u, v in planar_uv(cube).uv_layers["UVMap"]))
    return {"module": "mesh_ops", "checks": len(checks), "passed": checks}


__all__ += ["face_centers", "face_normals", "face_areas", "vertex_normals",
            "mesh_centroid", "mesh_bounds_size", "edge_length_stats",
            "triangulate_mesh", "flip_faces", "recalculate_outside",
            "transform_mesh", "join_meshes", "separate_loose_parts",
            "separate_by_material", "delete_faces", "decimate_mesh",
            "solidify_mesh", "mirror_mesh", "array_mesh",
            "radial_array_mesh", "screw_mesh", "deform_mesh",
            "displace_mesh", "box_project_uv", "planar_uv",
            "assign_material", "breadth_selftest"]


# ---- wave25: custom attributes wired --------------------------------------
def set_custom_attribute(mesh, name, values, domain="point"):
    """New mesh with a custom attribute (point/face/corner domain).

    ``values``: list (one per element) or fn(index, position_or_center).
    Length/type checked by IndexedMesh; input mesh never mutated.
    """
    _check_mesh(mesh)
    if domain not in ("point", "face", "corner"):
        raise MeshOpError(f"domain must be point/face/corner, got {domain!r}.")
    counts = {"point": len(mesh.vertices), "face": len(mesh.faces),
              "corner": mesh.corner_count}
    if callable(values):
        anchors = mesh.vertices if domain == "point" else face_centers(mesh)
        vals = [values(i, anchors[min(i, len(anchors) - 1)])
                for i in range(counts[domain])]
    else:
        vals = list(values)
    if len(vals) != counts[domain]:
        raise MeshOpError(f"custom attribute '{name}' ({domain}) needs "
                          f"{counts[domain]} values, got {len(vals)}.")
    import copy as _copy
    attrs = _copy.deepcopy(mesh.attributes)
    attrs.setdefault(domain, {})[str(name)] = vals
    return IndexedMesh(mesh.name, list(mesh.vertices), list(mesh.faces),
                       uv_layers={k: list(v) for k, v in mesh.uv_layers.items()} or None,
                       face_materials=list(mesh.face_materials),
                       material_slots=[s.copy() for s in mesh.material_slots],
                       attributes=attrs)


def get_custom_attribute(mesh, name, domain="point"):
    _check_mesh(mesh)
    try:
        return list(mesh.attributes[domain][str(name)])
    except KeyError:
        have = {d: sorted(a) for d, a in mesh.attributes.items() if a}
        raise MeshOpError(f"no custom attribute '{name}' on {domain} domain; "
                          f"mesh has {have or 'none'}. Set it with "
                          "set_custom_attribute(mesh, name, values).") from None


def custom_attribute_names(mesh):
    _check_mesh(mesh)
    return {d: sorted(a) for d, a in mesh.attributes.items()}


def apply_custom_attribute_materials(mesh, name, thresholds, domain="point"):
    """Wire a numeric custom attribute into face material slots.

    Face value = face-domain value, or mean of its point values;
    slot = number of thresholds the value reaches (clamped to slots).
    Returns new mesh (attribute kept), so renders actually change.
    """
    _check_mesh(mesh)
    th = sorted(float(t) for t in thresholds)
    if domain == "face":
        vals = get_custom_attribute(mesh, name, "face")
    elif domain == "point":
        pv = get_custom_attribute(mesh, name, "point")
        vals = [sum(float(pv[i]) for i in f) / len(f) for f in mesh.faces]
    else:
        raise MeshOpError("apply_custom_attribute_materials domain: point or face.")
    mats = [min(sum(float(v) >= t for t in th), len(mesh.material_slots) - 1)
            for v in vals]
    out = _rebuild(mesh, list(mesh.vertices), list(mesh.faces), mats)
    return out


__all__ += ["set_custom_attribute", "get_custom_attribute",
            "custom_attribute_names", "apply_custom_attribute_materials"]
