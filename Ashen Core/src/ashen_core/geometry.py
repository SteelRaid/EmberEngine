"""Original metric primitive and surface constructors.

Every primitive carries UVs (u right, v up, mostly 0..1 per face/part) so
Material.texture renders on it directly; untextured rendering is unchanged.

Speed (wave25, vs upstream Ashen 5a0eb6f which builds no UVs): topology
(face indices + corner UVs) for lathe/ring is cached per subdivision
count, box scales a cached unit template (exact: axis normals and UVs
do not depend on dimensions), lathe/ring vertices are built with NumPy
broadcasting instead of per-vertex Python loops, and internally built
meshes skip Mesh.__post_init__'s rescan because the constructors here
already validate finiteness, index range and degeneracy. Output order,
positions, normals and UVs match the previous implementation.
"""
import math
import numpy as np
from .scene import Mesh

# (rows, sides) / (segments, sides) -> (faces int64 Fx3, corner uvs f4)
_TOPOLOGY_CACHE = {}


def _mesh(positions, normals, uvs):
    """Mesh from arrays this module already validated (finite positions,
    unit nonzero normals, matching shapes); avoids a redundant rescan."""
    mesh = object.__new__(Mesh)
    mesh.positions = positions
    mesh.normals = normals
    mesh.uvs = uvs
    return mesh


# Wave34: large indexed expansions go through the Rust
# ashen_expand_indexed kernel (bit-identical positions/normals/uvs,
# same degenerate/finite rejection). The size gate keeps the Rust
# library unloaded for small scenes (wave33 RAM leg); below it the
# NumPy path below is already faster than upstream.
_RUST_EXPAND_MIN_FACES = 4096


def _expanded_rust(points, indices, vertex_uvs):
    """Rust expansion, or None when the library is unavailable."""
    from . import _rustpack
    lib = _rustpack.lib()
    if lib is None:
        return None
    points = np.ascontiguousarray(points, dtype='f4')
    faces32 = np.ascontiguousarray(indices, dtype=np.uint32)
    nf = len(faces32)
    out_pos = np.empty((nf * 3, 3), dtype='f4')
    out_nrm = np.empty((nf * 3, 3), dtype='f4')
    if vertex_uvs is None:
        uv_ptr = out_uv_ptr = None
        out_uv = None
    else:
        vertex_uvs = np.ascontiguousarray(vertex_uvs, dtype='f4')
        out_uv = np.empty((nf * 3, 2), dtype='f4')
        uv_ptr, out_uv_ptr = vertex_uvs.ctypes.data, out_uv.ctypes.data
    rc = lib.ashen_expand_indexed(
        points.ctypes.data, len(points), faces32.ctypes.data, nf,
        uv_ptr, out_pos.ctypes.data, out_nrm.ctypes.data, out_uv_ptr)
    if rc == -2:
        raise ValueError("degenerate triangle")
    if rc == -5:
        raise ValueError("Mesh vertices and normals must be finite with nonzero normals")
    if rc != 0:
        raise ValueError(f"ashen_expand_indexed error {rc}")
    return _mesh(out_pos, out_nrm, out_uv)


def _expanded(points, faces, corner_uvs=None, vertex_uvs=None):
    points = np.asarray(points, dtype='f4')
    indices = np.asarray(faces)
    if len(indices) == 0:
        raise ValueError("Mesh needs N×3 positions and normals with N divisible by three")
    if len(indices) >= _RUST_EXPAND_MIN_FACES:
        mesh = _expanded_rust(
            points, indices, vertex_uvs if corner_uvs is None else None)
        if mesh is not None:
            if corner_uvs is not None:  # lathe seam UVs are per-corner
                mesh.uvs = np.asarray(corner_uvs, dtype='f4').reshape(-1, 2)
            return mesh
    if not np.isfinite(points).all():
        raise ValueError("Mesh vertices and normals must be finite with nonzero normals")
    poly = points[indices]
    e1 = poly[:, 1] - poly[:, 0]
    e2 = poly[:, 2] - poly[:, 0]
    normals = np.empty_like(e1)
    normals[:, 0] = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
    normals[:, 1] = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
    normals[:, 2] = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    lengths = np.sqrt((normals * normals).sum(axis=1))
    if lengths.min() < 1e-10:
        raise ValueError("degenerate triangle")
    normals /= lengths[:, None]
    if corner_uvs is not None:
        uvs = np.asarray(corner_uvs, dtype='f4').reshape(-1, 2)
    elif vertex_uvs is not None:
        uvs = np.asarray(vertex_uvs, dtype='f4')[indices].reshape(-1, 2)
    else:
        uvs = None
    return _mesh(poly.reshape(-1, 3), np.repeat(normals, 3, axis=0), uvs)


def triangles(vertices, faces, uvs=None):
    """Indexed triangles; uvs (optional) is one (u, v) per vertex."""
    points = np.asarray(vertices, dtype='f4')
    indices = np.asarray(faces)
    if points.ndim != 2 or points.shape[1] != 3 or indices.ndim != 2 or indices.shape[1] != 3:
        raise ValueError("expected XYZ vertices and triples of zero-based indices")
    if indices.dtype.kind not in "iu" or (len(indices) and
            (indices.min() < 0 or indices.max() >= len(points))):
        raise ValueError("face index outside vertex array")
    vertex_uvs = None
    if uvs is not None:
        uv = np.asarray(uvs, dtype='f4')
        if uv.shape != (len(points), 2):
            raise ValueError("uvs must be one (u, v) per vertex")
        if not np.isfinite(uv).all():
            raise ValueError("Mesh uvs must be finite N×2, one (u, v) per corner")
        vertex_uvs = uv
    return _expanded(points, indices, vertex_uvs=vertex_uvs)


def prism(profile, depth):
    """Extrude a convex CCW polygon in XZ around the Y origin.

    Cap UVs map the profile bounding box to 0..1; side UVs run u along
    the profile perimeter (0..1 around) and v across the depth.
    """
    if not depth > 0 or not math.isfinite(depth) or len(profile) < 3:
        raise ValueError("prism requires a polygon and positive depth")
    n = len(profile)
    points = np.array([(x, y, z) for y in (-depth / 2, depth / 2)
                       for x, z in profile], dtype='f4')
    if not np.isfinite(points).all():
        raise ValueError("Mesh vertices and normals must be finite with nonzero normals")
    xs = [p[0] for p in profile]; zs = [p[1] for p in profile]
    span_x = max(max(xs) - min(xs), 1e-9); span_z = max(max(zs) - min(zs), 1e-9)
    min_x, min_z = min(xs), min(zs)
    cap_uv = [((x - min_x) / span_x, (z - min_z) / span_z) for x, z in profile]
    perimeter = [0.0]
    for i in range(n):
        a, b = profile[i], profile[(i + 1) % n]
        perimeter.append(perimeter[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    total = max(perimeter[-1], 1e-9)
    corner_uvs = []
    for i in range(1, n - 1):
        corner_uvs.extend([cap_uv[0], cap_uv[i], cap_uv[i + 1],
                           cap_uv[0], cap_uv[i + 1], cap_uv[i]])
    for i in range(n):
        u0, u1 = perimeter[i] / total, perimeter[i + 1] / total
        corner_uvs.extend([(u0, 0), (u0, 1), (u1, 1), (u0, 0), (u1, 1), (u1, 0)])
    key = ("prism", n)
    faces = _TOPOLOGY_CACHE.get(key)
    if faces is None:
        face_list = []
        for i in range(1, n - 1):
            face_list.extend([(0, i, i + 1), (n, n + i + 1, n + i)])
        for i in range(n):
            j = (i + 1) % n
            face_list.extend([(i, n + i, n + j), (i, n + j, j)])
        faces = np.array(face_list)
        if len(_TOPOLOGY_CACHE) > 64:
            _TOPOLOGY_CACHE.clear()
        _TOPOLOGY_CACHE[key] = faces
    # Analytic face normals (caps ±Y, sides from profile edge direction);
    # a zero-length profile edge is the degenerate-triangle case.
    x0, z0 = profile[0]
    for i in range(1, n - 1):
        area2 = abs((profile[i][0] - x0) * (profile[i + 1][1] - z0)
                    - (profile[i][1] - z0) * (profile[i + 1][0] - x0))
        if area2 < 1e-10:
            raise ValueError("degenerate triangle")
    face_normals = np.empty((len(faces), 3), dtype='f4')
    face_normals[:2 * (n - 2):2] = (0, -1, 0)
    face_normals[1:2 * (n - 2):2] = (0, 1, 0)
    for i in range(n):
        a, b = profile[i], profile[(i + 1) % n]
        dx, dz = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dz)
        if depth * length < 1e-10:
            raise ValueError("degenerate triangle")
        normal = (dz / length, 0, -dx / length)
        face_normals[2 * (n - 2) + 2 * i] = normal
        face_normals[2 * (n - 2) + 2 * i + 1] = normal
    return _mesh(points[faces].reshape(-1, 3),
                 np.repeat(face_normals, 3, axis=0),
                 np.asarray(corner_uvs, dtype='f4'))


_BOX_TEMPLATE = None
# Side-corner u slots into the perimeter fractions [0, w, w+h, 2w+h, 2w+2h]
# (corners 12..35; cap UVs before them are dimension-independent).
_BOX_SIDE_U = np.array([0, 0, 1, 0, 1, 1, 1, 1, 2, 1, 2, 2,
                        2, 2, 3, 2, 3, 3, 3, 3, 4, 3, 4, 4])


def box(width=1, depth=1, height=1):
    if width <= 0 or depth <= 0 or height <= 0:
        raise ValueError("box dimensions must be positive")
    if not (math.isfinite(width) and math.isfinite(depth)
            and math.isfinite(height)):
        raise ValueError("Mesh vertices and normals must be finite with nonzero normals")
    global _BOX_TEMPLATE
    if _BOX_TEMPLATE is None:
        unit = prism([(-0.5, 0), (0.5, 0), (0.5, 1), (-0.5, 1)], 1)
        _BOX_TEMPLATE = (unit.positions, unit.normals, unit.uvs)
    positions, normals, template_uvs = _BOX_TEMPLATE
    # Scaling x by width / y by depth / z by height is exact for the
    # template coordinates (±0.5, ±0.5, 0/1) and axis normals are
    # dimension-independent; only side u (perimeter fraction) depends
    # on width/height, so it is rewritten on the UV copy.
    uvs = template_uvs.copy()
    fractions = np.array([0, width, width + height, 2 * width + height,
                          2 * width + 2 * height]) / (2 * width + 2 * height)
    uvs[12:, 0] = fractions[_BOX_SIDE_U]
    return _mesh(positions * np.array([width, depth, height], dtype='f4'),
                 normals.copy(), uvs)


def _lathe_topology(rows, sides):
    key = ("lathe", rows, sides)
    cached = _TOPOLOGY_CACHE.get(key)
    if cached is not None:
        return cached
    i = np.arange(sides)
    i_next = (i + 1) % sides
    base = (np.arange(rows - 1) * sides)[:, None] + i[None, :]
    base_next = (np.arange(rows - 1) * sides)[:, None] + i_next[None, :]
    side_faces = np.empty(((rows - 1) * sides * 2, 3), dtype=np.int64)
    side_faces[0::2] = np.stack([base, base_next, base_next + sides], axis=-1).reshape(-1, 3)
    side_faces[1::2] = np.stack([base, base_next + sides, base + sides], axis=-1).reshape(-1, 3)
    cap_i = np.arange(1, sides - 1)
    top = (rows - 1) * sides
    cap_faces = np.empty((len(cap_i) * 2, 3), dtype=np.int64)
    cap_faces[0::2] = np.stack([np.zeros_like(cap_i), cap_i + 1, cap_i], axis=-1)
    cap_faces[1::2] = np.stack([np.full_like(cap_i, top), top + cap_i, top + cap_i + 1], axis=-1)
    faces = np.concatenate([side_faces, cap_faces])

    u0 = np.broadcast_to((i / sides)[None, :], (rows - 1, sides)).ravel()
    u1 = np.broadcast_to(((i + 1) / sides)[None, :], (rows - 1, sides)).ravel()
    v = np.arange(rows) / (rows - 1)
    v0 = np.repeat(v[:-1], sides)
    v1 = np.repeat(v[1:], sides)
    side_uvs = np.empty(((rows - 1) * sides * 6, 2), dtype='f4')
    for slot, (u, vv) in enumerate([(u0, v0), (u1, v0), (u1, v1),
                                    (u0, v0), (u1, v1), (u0, v1)]):
        side_uvs[slot::6, 0] = u
        side_uvs[slot::6, 1] = vv
    angles = math.tau * i / sides
    cap_ring = np.stack([0.5 + np.cos(angles) / 2, 0.5 + np.sin(angles) / 2], axis=-1)
    cap_uvs = np.empty((len(cap_i) * 6, 2), dtype='f4')
    for slot, ring_uv in enumerate([cap_ring[0], cap_ring[cap_i + 1], cap_ring[cap_i],
                                    cap_ring[0], cap_ring[cap_i], cap_ring[cap_i + 1]]):
        cap_uvs[slot::6] = ring_uv
    result = (faces, np.concatenate([side_uvs, cap_uvs]))
    if len(_TOPOLOGY_CACHE) > 64:
        _TOPOLOGY_CACHE.clear()
    _TOPOLOGY_CACHE[key] = result
    return result


def lathe(profile, sides=48):
    """Revolve [(radius,z), ...] about Z, with closed ends and flat facets.

    Side UVs: u around (0..1, seam wraps), v along the profile rows.
    Cap UVs are planar over the end ring's bounding disc.
    """
    if sides < 3 or len(profile) < 2 or any(r <= 0 for r, z in profile):
        raise ValueError("lathe requires positive radii, two rings and at least three sides")
    if any(not math.isfinite(r) or not math.isfinite(z) for r, z in profile):
        raise ValueError("Mesh vertices and normals must be finite with nonzero normals")
    radii = np.array([r for r, _ in profile], dtype=float)
    heights = np.array([z for _, z in profile], dtype=float)
    angles = math.tau * np.arange(sides) / sides
    verts = np.empty((len(profile) * sides, 3))
    verts[:, 0] = (radii[:, None] * np.cos(angles)[None, :]).ravel()
    verts[:, 1] = (radii[:, None] * np.sin(angles)[None, :]).ravel()
    verts[:, 2] = np.repeat(heights, sides)
    faces, corner_uvs = _lathe_topology(len(profile), sides)
    return _expanded(verts, faces, corner_uvs.copy())


def cylinder(radius=0.5, height=1, sides=48):
    if height <= 0:
        raise ValueError("height must be positive")
    if not math.isfinite(height):
        raise ValueError("Mesh vertices and normals must be finite with nonzero normals")
    return lathe([(radius, 0), (radius, height)], sides)


def _ring_topology(segments, sides):
    key = ("ring", segments, sides)
    cached = _TOPOLOGY_CACHE.get(key)
    if cached is not None:
        return cached
    i = np.arange(segments)[:, None]
    j = np.arange(sides)[None, :]
    k = (i * sides + j).ravel()
    m = (((i + 1) % segments) * sides + j).ravel()
    k_next = (i * sides + (j + 1) % sides).ravel()
    m_next = (((i + 1) % segments) * sides + (j + 1) % sides).ravel()
    faces = np.empty((segments * sides * 2, 3), dtype=np.int64)
    faces[0::2] = np.stack([k, m, m_next], axis=-1)
    faces[1::2] = np.stack([k, m_next, k_next], axis=-1)
    u0 = np.broadcast_to((np.arange(segments) / segments)[:, None], (segments, sides)).ravel()
    u1 = np.broadcast_to(((np.arange(segments) + 1) / segments)[:, None], (segments, sides)).ravel()
    v0 = np.broadcast_to((np.arange(sides) / sides)[None, :], (segments, sides)).ravel()
    v1 = np.broadcast_to(((np.arange(sides) + 1) / sides)[None, :], (segments, sides)).ravel()
    corner_uvs = np.empty((segments * sides * 6, 2), dtype='f4')
    for slot, (u, vv) in enumerate([(u0, v0), (u1, v0), (u1, v1),
                                    (u0, v0), (u1, v1), (u0, v1)]):
        corner_uvs[slot::6, 0] = u
        corner_uvs[slot::6, 1] = vv
    result = (faces, corner_uvs)
    if len(_TOPOLOGY_CACHE) > 64:
        _TOPOLOGY_CACHE.clear()
    _TOPOLOGY_CACHE[key] = result
    return result


def ring(radius, tube, segments=96, sides=10):
    """Smooth torus in the XY plane, centred on the origin.

    UVs: u around the main ring, v around the tube (both wrap 0..1).
    """
    if not radius > tube > 0 or min(segments, sides) < 3:
        raise ValueError("ring requires radius > tube > 0 and at least three subdivisions")
    if not (math.isfinite(radius) and math.isfinite(tube)):
        raise ValueError("Mesh vertices and normals must be finite with nonzero normals")
    a = math.tau * np.arange(segments) / segments
    b = math.tau * np.arange(sides) / sides
    cos_a, sin_a = np.cos(a)[:, None], np.sin(a)[:, None]
    cos_b, sin_b = np.cos(b)[None, :], np.sin(b)[None, :]
    ring_r = radius + tube * cos_b
    verts = np.empty((segments, sides, 3))
    verts[:, :, 0] = ring_r * cos_a
    verts[:, :, 1] = ring_r * sin_a
    verts[:, :, 2] = tube * sin_b
    normals = np.empty((segments, sides, 3))
    normals[:, :, 0] = cos_a * cos_b
    normals[:, :, 1] = sin_a * cos_b
    normals[:, :, 2] = sin_b
    faces, corner_uvs = _ring_topology(segments, sides)
    ids = faces.ravel()
    return _mesh(verts.reshape(-1, 3)[ids].astype('f4'),
                 normals.reshape(-1, 3)[ids].astype('f4'),
                 corner_uvs.copy())
