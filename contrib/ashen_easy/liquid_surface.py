"""Marching-cubes liquid surface + foam/spray secondaries for Ashen.

The two pieces ``liquid.py`` deliberately lacked (its surface was
blocky voxel faces, and it had no secondary particles)::

    from liquid import dam_break
    from liquid_surface import surface_mesh, FoamSpray

    sim = dam_break()
    foam = FoamSpray()                  # foam + spray, one system
    for _ in range(48):
        sim.step(1 / 24)
        foam.spawn_from(sim, 1 / 24)    # churn / crest -> secondaries
        foam.step(1 / 24, sim)          # spray ballistic, foam advected
    mesh = surface_mesh(sim)            # smooth, watertight, normals
    mesh.save_obj("surface.obj")
    print(mesh.stats(), foam.stats())
    foam.save_ply("foam_spray.ply")

Marching cubes: the liquid density is voxelised, lightly blurred,
zero-padded (so the surface closes at the domain walls) and
polygonised cell by cell.  Every surface vertex lies on a cube edge,
linearly interpolated to the iso value, and carries a smooth normal
from the field gradient -- not a flat voxel face.  Per cube, the
contour segments on the six faces (ambiguous saddle faces resolved
by the face-centre value, identically for the neighbouring cube, so
shared segments match) are joined into closed loops and triangulated
as a fan.  That is the classic marching-cubes construction with the
256-case triangle table replaced by loop joining: same edge
vertices, same watertightness, no table to get wrong, and
``mesh.is_watertight()`` / ``mesh.volume()`` prove it on the result
instead of the docstring claiming it.  ``marching_cubes(field, ...)``
works on any scalar field (inside = value >= iso), so an analytic
sphere can be checked against 4/3*pi*r^3 exactly.

Foam/spray/bubbles (Ihmsen et al. 2012, simplified to shot scale):
each liquid particle gets a foam potential from trapped air
(velocity difference to its neighbours), wave crest (surface
particle moving up) and kinetic energy.  Fast upward detached
surface particles become *spray* (ballistic, gravity + drag,
converts to foam when it lands back on the liquid or an obstacle);
churned surface particles become *foam* (advected by the nearest
liquid velocity, decays over a few seconds); churned *deep*
particles become *bubbles* (buoyant: they rise through the liquid
at ``bubble_rise`` m/s and convert to foam when they reach the
surface).  Secondaries are visual only -- they never feed back
into the FLIP/SPH solve, so turning them up cannot destabilise
the sim.  Deterministic per seed, capped, numpy required (an
Ashen Core dependency); scipy's KDTree is used when present, with
a chunked brute-force fallback.  Secondaries collide with the
domain box, obstacle AABBs and the liquid surface.

Surface depth: ``surface_mesh(sim, method="sdf")`` reconstructs a
signed-distance level set from the particles (field = particle
radius - distance to nearest particle, so droplets stay round
instead of splat-blurred); ``method="density"`` is the original
splatted-density iso.  ``taubin=N`` applies volume-preserving
Taubin smoothing to the mesh; ``velocities=True`` attaches
per-vertex velocity (inverse-distance from nearby particles, for
motion blur / whitewater shading); ``Mesh.curvature()`` gives
signed mean-curvature estimates, ``Mesh.smooth()`` Taubin-smooths
any mesh, ``Mesh.save_ply()`` writes normals + velocity.

Honest limits: surface resolution is the voxel grid (default the
sim's FLIP resolution; pass ``resolution=`` up to ~96^3 for hero
shots -- cost is linear in surface cells, in Python, so 96^3 takes
seconds, not milliseconds); the SDF is reconstructed per export,
not a narrow-band level set advected with the sim; foam/bubbles
are points, not a whitewater volume mesh.  Units: metres, seconds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

__all__ = [
    "Mesh", "marching_cubes", "surface_mesh", "sdf_field",
    "FoamSpray", "HAS_NUMPY",
]

HAS_NUMPY = _np is not None
_MAX_SECONDARIES = 20_000

# Cube corners (x, y, z) and the 12 edges / 6 faces over them.
_CORNERS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
            (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0),
          (4, 5), (5, 6), (6, 7), (7, 4),
          (0, 4), (1, 5), (2, 6), (3, 7)]
# Faces as corner cycles with outward normals; face edge i joins
# corner i to corner i+1.
_FACES = [((0, 1, 2, 3), (0, 0, -1)), ((4, 5, 6, 7), (0, 0, 1)),
          ((0, 1, 5, 4), (0, -1, 0)), ((3, 2, 6, 7), (0, 1, 0)),
          ((0, 3, 7, 4), (-1, 0, 0)), ((1, 2, 6, 5), (1, 0, 0))]
_EDGE_OF = {frozenset(e): i for i, e in enumerate(_EDGES)}


def _require_numpy():
    if _np is None:
        raise ImportError(
            "liquid_surface needs numpy (an Ashen Core dependency); "
            "install numpy to use marching cubes / foam / spray")


def _num(value, name, lo=None, hi=None):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if lo is not None and value < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value}")
    return value


# ------------------------------------------------------------------ mesh
@dataclass
class Mesh:
    """Triangle mesh with smooth normals: vertices/faces/normals.

    ``velocities`` is optional per-vertex velocity (same length as
    vertices, or empty) for motion blur / whitewater shading.
    """
    vertices: list          # [(x, y, z), ...]
    faces: list             # [(i, j, k), ...] 0-based, outward winding
    normals: list           # per-vertex unit normals, outward
    velocities: list = None  # per-vertex (vx, vy, vz) or None

    def __post_init__(self):
        if self.velocities is None:
            self.velocities = []

    def __len__(self):
        return len(self.faces)

    def _arrays(self):
        _require_numpy()
        return (_np.asarray(self.vertices, dtype=float).reshape(-1, 3),
                _np.asarray(self.faces, dtype=int).reshape(-1, 3))

    def volume(self):
        """Signed enclosed volume (positive = outward winding)."""
        if not self.faces:
            return 0.0
        v, f = self._arrays()
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        return float(_np.sum(_np.einsum("ij,ij->i", a,
                                        _np.cross(b, c))) / 6.0)

    def area(self):
        if not self.faces:
            return 0.0
        v, f = self._arrays()
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        return float(0.5 * _np.sum(_np.linalg.norm(
            _np.cross(b - a, c - a), axis=1)))

    def bbox(self):
        if not self.vertices:
            zero = (0.0, 0.0, 0.0)
            return zero, zero
        v, _ = self._arrays()
        return (tuple(v.min(axis=0).tolist()),
                tuple(v.max(axis=0).tolist()))

    def is_watertight(self):
        """Every undirected edge shared by exactly 2 faces, wound in
        opposite directions (a closed, consistently oriented solid)."""
        if not self.faces:
            return False
        directed = {}
        for a, b, c in self.faces:
            for e in ((a, b), (b, c), (c, a)):
                directed[e] = directed.get(e, 0) + 1
        return all(count == 1 and directed.get((b, a), 0) == 1
                   for (a, b), count in directed.items())

    def _neighbours(self):
        neighbours = [set() for _ in self.vertices]
        for a, b, c in self.faces:
            neighbours[a].update((b, c))
            neighbours[b].update((a, c))
            neighbours[c].update((a, b))
        return neighbours

    def curvature(self):
        """Signed mean-curvature estimate per vertex (1/m).

        Cotan Laplacian (Meyer et al.): K_i = (1/(2 A_i)) sum_j
        (cot a_ij + cot b_ij) (x_j - x_i) = -2 H n for a sphere
        (H = 1/r, n outward), A_i = barycentric vertex area.
        Sign from the vertex normal (positive = convex outward,
        like a droplet).  For foam masking / whitewater shading.
        """
        _require_numpy()
        if not self.vertices or not self.faces:
            return [0.0] * len(self.vertices)
        v, f = self._arrays()
        normals = _np.asarray(self.normals, dtype=float).reshape(-1, 3)
        lap = _np.zeros_like(v)
        area = _np.zeros(len(v))
        for corner in range(3):
            i = f[:, corner]
            j = f[:, (corner + 1) % 3]
            k = f[:, (corner + 2) % 3]
            # cotangent of angle at k, opposite edge (i, j)
            a = v[i] - v[k]
            b = v[j] - v[k]
            cross = _np.linalg.norm(_np.cross(a, b), axis=1)
            cot = _np.einsum("ij,ij->i", a, b) \
                / _np.maximum(cross, 1e-18)
            _np.add.at(lap, i, cot[:, None] * (v[j] - v[i]))
            _np.add.at(lap, j, cot[:, None] * (v[i] - v[j]))
            if corner == 0:
                face_area = 0.5 * cross
                for c in range(3):
                    _np.add.at(area, f[:, c], face_area / 3.0)
        ok = area > 1e-18
        lap[ok] /= (2.0 * area[ok])[:, None]
        out = -0.5 * _np.einsum("ij,ij->i", lap, normals)
        out[~ok] = 0.0
        return out.tolist()

    def smooth(self, iterations=5, lam=0.5, mu=-0.53):
        """Taubin smoothing: alternate shrink (lam) / inflate (mu)
        Laplacian passes so volume is preserved while marching-
        cubes stair-steps relax.  Returns a new Mesh with face-
        averaged vertex normals; velocities carried over."""
        _require_numpy()
        iterations = int(_num(iterations, "iterations", lo=0))
        if not self.vertices or iterations == 0:
            return Mesh(list(self.vertices), list(self.faces),
                        list(self.normals), list(self.velocities))
        v, f = self._arrays()
        neighbours = [sorted(s) for s in self._neighbours()]

        def laplacian_pass(points, factor):
            moved = points.copy()
            for idx, nbrs in enumerate(neighbours):
                if nbrs:
                    moved[idx] = points[idx] + factor * (
                        points[nbrs].mean(axis=0) - points[idx])
            return moved

        for _ in range(iterations):
            v = laplacian_pass(v, lam)
            v = laplacian_pass(v, mu)
        # recompute smooth vertex normals from faces
        normals = _np.zeros_like(v)
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        face_n = _np.cross(b - a, c - a)
        for corner in range(3):
            _np.add.at(normals, f[:, corner], face_n)
        lengths = _np.linalg.norm(normals, axis=1)
        ok = lengths > 1e-18
        normals[ok] /= lengths[ok][:, None]
        normals[~ok] = (0.0, 0.0, 1.0)
        return Mesh([tuple(p) for p in v.tolist()],
                    list(self.faces),
                    [tuple(n) for n in normals.tolist()],
                    list(self.velocities))

    def stats(self):
        lo, hi = self.bbox()
        out = {"vertices": len(self.vertices),
               "faces": len(self.faces),
               "volume": self.volume(), "area": self.area(),
               "bbox_min": lo, "bbox_max": hi,
               "watertight": self.is_watertight()}
        if self.velocities:
            speeds = _np.linalg.norm(
                _np.asarray(self.velocities, dtype=float), axis=1)
            out["mean_vertex_speed"] = float(speeds.mean())
            out["max_vertex_speed"] = float(speeds.max())
        return out

    def save_obj(self, path):
        """OBJ with smooth vertex normals. Returns face count."""
        lines = [f"# ashen_easy marching-cubes surface, "
                 f"{len(self.faces)} faces"]
        lines += [f"v {x:.6g} {y:.6g} {z:.6g}"
                  for x, y, z in self.vertices]
        lines += [f"vn {x:.6g} {y:.6g} {z:.6g}"
                  for x, y, z in self.normals]
        lines += [f"f {a+1}//{a+1} {b+1}//{b+1} {c+1}//{c+1}"
                  for a, b, c in self.faces]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
        return len(self.faces)

    def save_ply(self, path):
        """ASCII PLY mesh with normals and (when present) velocity
        attributes.  Returns face count."""
        has_vel = len(self.velocities) == len(self.vertices) \
            and bool(self.vertices)
        lines = ["ply", "format ascii 1.0",
                 f"element vertex {len(self.vertices)}",
                 "property float x", "property float y",
                 "property float z",
                 "property float nx", "property float ny",
                 "property float nz"]
        if has_vel:
            lines += ["property float vx", "property float vy",
                      "property float vz"]
        lines += [f"element face {len(self.faces)}",
                  "property list uchar int vertex_indices",
                  "end_header"]
        for idx, vertex in enumerate(self.vertices):
            row = [*vertex, *self.normals[idx]]
            if has_vel:
                row += list(self.velocities[idx])
            lines.append(" ".join(f"{c:.6g}" for c in row))
        for a, b, c in self.faces:
            lines.append(f"3 {a} {b} {c}")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
        return len(self.faces)


def _blur(field, passes):
    """Separable [1,2,1]/4 box blur, edge-clamped, per pass."""
    out = field
    for _ in range(passes):
        for axis in range(3):
            lo = _np.roll(out, 1, axis=axis)
            hi = _np.roll(out, -1, axis=axis)
            sl = [slice(None)] * 3
            sl[axis] = 0
            lo[tuple(sl)] = out[tuple(sl)]
            sl[axis] = -1
            hi[tuple(sl)] = out[tuple(sl)]
            out = 0.25 * (lo + 2.0 * out + hi)
    return out


def marching_cubes(field, iso=0.5, origin=(0.0, 0.0, 0.0),
                   spacing=(1.0, 1.0, 1.0)):
    """Polygonise ``field`` (nz, ny, nx) at ``iso``; inside >= iso.

    ``origin`` is the world position of node (0, 0, 0); ``spacing``
    is (dx, dy, dz) between nodes.  Returns a watertight ``Mesh``
    whenever the iso surface does not touch the field boundary
    (pad with below-iso values, as ``surface_mesh`` does, to close
    it there).  Vertices are shared between cubes (indexed mesh).
    """
    _require_numpy()
    np = _np
    field = np.asarray(field, dtype=float)
    if field.ndim != 3 or min(field.shape) < 2:
        raise ValueError(f"field must be 3D with each axis >= 2, "
                         f"got shape {field.shape}")
    if not np.all(np.isfinite(field)):
        raise ValueError("field must be finite")
    iso = _num(iso, "iso")
    origin = tuple(float(o) for o in origin)
    spacing = tuple(_num(s, "spacing", lo=1e-9) for s in spacing)
    if len(origin) != 3 or len(spacing) != 3:
        raise ValueError("origin and spacing must be three numbers")
    nz, ny, nx = field.shape
    # Gradient (z, y, x order from np.gradient) -> outward = -grad.
    grad = np.gradient(field, spacing[2], spacing[1], spacing[0])
    inside = field >= iso

    vertices, normals, faces = [], [], []
    vert_of_edge = {}

    def edge_vertex(node_a, node_b):
        """Shared interpolated vertex on grid edge node_a--node_b,
        nodes as (i, j, k) x/y/z indices."""
        key = (node_a, node_b) if node_a < node_b else (node_b, node_a)
        idx = vert_of_edge.get(key)
        if idx is not None:
            return idx
        (ax, ay, az), (bx, by, bz) = key
        va, vb = field[az, ay, ax], field[bz, by, bx]
        t = 0.5 if vb == va else min(1.0, max(0.0, (iso - va) / (vb - va)))
        pos = tuple(origin[d] + (key[0][d] + t * (key[1][d] - key[0][d]))
                    * spacing[d] for d in range(3))
        g = np.array([grad[2 - d][az, ay, ax]
                      + t * (grad[2 - d][bz, by, bx]
                             - grad[2 - d][az, ay, ax])
                      for d in range(3)])
        norm = float(np.linalg.norm(g))
        normal = tuple((-g / norm).tolist()) if norm > 1e-12 \
            else (0.0, 0.0, 1.0)
        vert_of_edge[key] = idx = len(vertices)
        vertices.append(pos)
        normals.append(normal)
        return idx

    # Only cells straddling the iso surface do any work.
    cell_inside = np.zeros((nz - 1, ny - 1, nx - 1), dtype=int)
    for dx, dy, dz in _CORNERS:
        cell_inside += inside[dz:dz + nz - 1, dy:dy + ny - 1,
                              dx:dx + nx - 1]
    ks, js, is_ = np.nonzero((cell_inside > 0) & (cell_inside < 8))

    for i, j, k in zip(is_.tolist(), js.tolist(), ks.tolist()):
        nodes = [(i + dx, j + dy, k + dz) for dx, dy, dz in _CORNERS]
        corner_in = [bool(inside[n[2], n[1], n[0]]) for n in nodes]
        corner_val = [field[n[2], n[1], n[0]] for n in nodes]
        # Crossing edge -> shared vertex id.
        point = {}
        for e, (a, b) in enumerate(_EDGES):
            if corner_in[a] != corner_in[b]:
                point[e] = edge_vertex(nodes[a], nodes[b])
        # Contour segments from the six faces, each oriented so
        # the inside of the face is on its right viewed from outside
        # the cube.  The neighbouring cube sees the same segment
        # from the opposite side and orients it oppositely, which
        # is what makes the whole mesh consistently wound -- a
        # geometric (mean-normal) flip gets patches near walls
        # wrong, measured on a dam break.
        def corner_world(c):
            dx, dy, dz = _CORNERS[c]
            return np.array([origin[0] + (i + dx) * spacing[0],
                             origin[1] + (j + dy) * spacing[1],
                             origin[2] + (k + dz) * spacing[2]])

        next_of = {}
        for face, face_normal in _FACES:
            face_edges = [_EDGE_OF[frozenset((face[m], face[(m + 1) % 4]))]
                          for m in range(4)]
            crossing = [m for m, e in enumerate(face_edges) if e in point]
            if len(crossing) == 2:
                inside_ref = np.mean(
                    [corner_world(c) for c in face if corner_in[c]],
                    axis=0)
                segments = [(crossing[0], crossing[1], inside_ref)]
            elif len(crossing) == 4:
                # Saddle: pair around the corners the face centre
                # disagrees with, so the contour separates them.
                centre_in = sum(corner_val[c] for c in face) / 4.0 >= iso
                face_centre = np.mean([corner_world(c) for c in face],
                                      axis=0)
                segments = []
                for m in range(4):
                    if corner_in[face[m]] != centre_in:
                        ref = corner_world(face[m]) \
                            if corner_in[face[m]] else face_centre
                        segments.append(((m - 1) % 4, m, ref))
            else:
                continue
            n_f = np.array(face_normal, dtype=float)
            for m, n, ref in segments:
                a, b = point[face_edges[m]], point[face_edges[n]]
                pa, pb = np.array(vertices[a]), np.array(vertices[b])
                left = np.cross(n_f, pb - pa)
                if float(np.dot(left, ref - 0.5 * (pa + pb))) > 0:
                    a, b = b, a
                next_of[a] = b
        # Join directed segments into closed loops, fan-triangulate.
        unseen = set(next_of)
        while unseen:
            start = unseen.pop()
            loop = [start]
            cur = next_of.get(start)
            while cur is not None and cur != start:
                loop.append(cur)
                unseen.discard(cur)
                cur = next_of.get(cur)
            if len(loop) < 3:
                continue
            pts = np.array([vertices[v] for v in loop])
            outward = np.mean([normals[v] for v in loop], axis=0)
            if len(loop) == 3:
                faces.append(tuple(loop))
            else:
                centre = tuple(pts.mean(axis=0).tolist())
                n = outward / max(float(np.linalg.norm(outward)), 1e-12)
                centre_id = len(vertices)
                vertices.append(centre)
                normals.append(tuple(n.tolist()))
                for m in range(len(loop)):
                    faces.append((centre_id, loop[m],
                                  loop[(m + 1) % len(loop)]))
    # Prune edge vertices no face ended up using (degenerate loops):
    # they dilute curvature/velocity attributes and bloat exports.
    if faces:
        used = sorted({v for face in faces for v in face})
        if len(used) < len(vertices):
            remap = {old: new for new, old in enumerate(used)}
            vertices = [vertices[v] for v in used]
            normals = [normals[v] for v in used]
            faces = [tuple(remap[v] for v in face) for face in faces]
    return Mesh(vertices, faces, normals)


def _sim_spacing(sim):
    spacing = getattr(sim, "_spacing", None)
    if spacing:
        return float(spacing)
    return min(sim.cell) * 0.55


def sdf_field(sim, resolution=None, radius_factor=0.75):
    """Signed-distance level set of the particle cloud.

    Returns (field, origin, spacing) with field = particle_radius
    - distance to nearest particle (positive inside, matching
    ``marching_cubes`` inside >= iso at iso=0), sampled at voxel
    centres of ``resolution`` (default the sim resolution) and
    zero-padded by one cell of negative values so the surface
    closes at domain walls.  ``radius_factor`` x particle spacing
    is the particle radius; 0.75 measured +1.2% volume error on
    a particle sphere (0.85: +7.6%, 0.65: -9.6%).
    """
    _require_numpy()
    radius_factor = _num(radius_factor, "radius_factor", lo=0.05)
    res = tuple(resolution) if resolution else tuple(sim.resolution)
    if len(res) != 3 or any(int(r) < 2 for r in res):
        raise ValueError(f"resolution must be three ints >= 2, {res}")
    res = tuple(int(r) for r in res)
    cell = tuple(sim.size[a] / res[a] for a in range(3))
    axes = [sim.origin[a] + (_np.arange(res[a]) + 0.5) * cell[a]
            for a in range(3)]
    zz, yy, xx = _np.meshgrid(axes[2], axes[1], axes[0],
                              indexing="ij")
    nodes = _np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    pos = _np.asarray(sim._pos, dtype=float).reshape(-1, 3) \
        if hasattr(sim, "_pos") else \
        _np.asarray(sim.positions(), dtype=float).reshape(-1, 3)
    radius = radius_factor * _sim_spacing(sim)
    if len(pos) == 0:
        field = _np.full(res[::-1], -radius)
    else:
        try:
            from scipy.spatial import cKDTree
            dist, _idx = cKDTree(pos).query(nodes, workers=1)
        except ImportError:
            dist = _np.empty(len(nodes))
            for start in range(0, len(nodes), 2048):
                chunk = nodes[start:start + 2048]
                d2 = _np.sum((chunk[:, None, :] - pos[None]) ** 2,
                             axis=2)
                dist[start:start + 2048] = _np.sqrt(d2.min(axis=1))
        field = (radius - dist).reshape(res[::-1])
    padded = _np.pad(field, 1, constant_values=-radius)
    origin = tuple(sim.origin[a] + cell[a] / 2 - cell[a]
                   for a in range(3))
    return padded, origin, cell


def _attach_velocities(mesh, sim, neighbours=8):
    """Per-vertex velocity: inverse-distance-weighted average of
    the nearest liquid particles (motion-blur attribute)."""
    if not mesh.vertices or not len(sim):
        return mesh
    pos = _np.asarray(sim._pos, dtype=float).reshape(-1, 3)
    vel = _np.asarray(sim._vel, dtype=float).reshape(-1, 3)
    verts = _np.asarray(mesh.vertices, dtype=float)
    k = max(1, min(neighbours, len(pos)))
    try:
        from scipy.spatial import cKDTree
        dist, idx = cKDTree(pos).query(verts, k=k)
    except ImportError:
        dist = _np.empty((len(verts), k))
        idx = _np.empty((len(verts), k), dtype=int)
        for start in range(0, len(verts), 1024):
            chunk = verts[start:start + 1024]
            d2 = _np.sum((chunk[:, None, :] - pos[None]) ** 2, axis=2)
            part = _np.argpartition(d2, k - 1, axis=1)[:, :k]
            idx[start:start + 1024] = part
            dist[start:start + 1024] = _np.sqrt(
                _np.take_along_axis(d2, part, axis=1))
    if k == 1:
        dist, idx = dist[:, None], idx[:, None]
    weights = 1.0 / _np.maximum(dist, 1e-6) ** 2
    weights /= weights.sum(axis=1, keepdims=True)
    vertex_vel = _np.einsum("vk,vkd->vd", weights, vel[idx])
    mesh.velocities = [tuple(v) for v in vertex_vel.tolist()]
    return mesh


def surface_mesh(sim, iso=0.35, resolution=None, smooth=1,
                 method="density", radius_factor=0.75, taubin=0,
                 velocities=False):
    """Smooth marching-cubes surface of a ``liquid.Liquid`` sim.

    ``method="density"`` (default): density voxelised
    (``sim.voxelize``), blurred ``smooth`` passes, iso in voxelize
    units (resting fill ~1, so 0.35 sits a little outside the
    particle cloud).  ``method="sdf"``: signed-distance level set
    (``sdf_field``, ``radius_factor`` x spacing particle radius)
    -- rounder droplets, sharper thin sheets.  Both zero/negative
    pad so the mesh closes at domain walls.  ``taubin=N`` applies
    N volume-preserving smoothing iterations; ``velocities=True``
    attaches per-vertex velocity.
    """
    _require_numpy()
    if method not in ("density", "sdf"):
        raise ValueError(
            f"method must be 'density' or 'sdf', got {method!r}")
    taubin = int(_num(taubin, "taubin", lo=0, hi=100))
    if method == "sdf":
        field, origin, cell = sdf_field(
            sim, resolution=resolution, radius_factor=radius_factor)
        mesh = marching_cubes(field, iso=0.0, origin=origin,
                              spacing=cell)
    else:
        smooth = int(_num(smooth, "smooth", lo=0, hi=8))
        density = _np.asarray(sim.voxelize(resolution), dtype=float)
        if smooth:
            density = _blur(density, smooth)
        res = density.shape[::-1]                  # (nx, ny, nz)
        cell = tuple(sim.size[a] / res[a] for a in range(3))
        padded = _np.pad(density, 1, constant_values=0.0)
        # Node (0,0,0) of the padded field sits one cell outside
        # the first voxel centre.
        origin = tuple(sim.origin[a] + cell[a] / 2 - cell[a]
                       for a in range(3))
        mesh = marching_cubes(padded, iso=iso, origin=origin,
                              spacing=cell)
    if taubin:
        mesh = mesh.smooth(iterations=taubin)
    if velocities:
        mesh = _attach_velocities(mesh, sim)
    return mesh


# ------------------------------------------------------------- foam/spray
class FoamSpray:
    """Secondary foam + spray particles spawned from a liquid sim.

    ``amount`` scales spawn rate (1 = default look, 0 = off);
    ``bubble_amount`` scales underwater bubbles separately.
    Thresholds are in m/s: ``churn`` = neighbour velocity difference
    that counts as trapped air, ``spray_speed`` / ``spray_up`` =
    surface particle speed / upward speed that throws spray instead
    of laying foam, ``bubble_rise`` = buoyant rise speed through
    the liquid.  Lifetimes in seconds.  Visual only.
    """

    FOAM, SPRAY, BUBBLE = 0, 1, 2

    def __init__(self, amount=1.0, churn=0.35, spray_speed=1.5,
                 spray_up=1.0, foam_life=3.0, spray_life=2.0,
                 drag=0.4, seed=0, cap=_MAX_SECONDARIES,
                 bubble_amount=None, bubble_life=4.0,
                 bubble_rise=0.35):
        _require_numpy()
        self.amount = _num(amount, "amount", lo=0.0)
        self.churn = _num(churn, "churn", lo=1e-6)
        self.spray_speed = _num(spray_speed, "spray_speed", lo=0.0)
        self.spray_up = _num(spray_up, "spray_up")
        self.foam_life = _num(foam_life, "foam_life", lo=1e-6)
        self.spray_life = _num(spray_life, "spray_life", lo=1e-6)
        # None = follow amount (amount=0 turns everything off)
        self.bubble_amount = self.amount if bubble_amount is None \
            else _num(bubble_amount, "bubble_amount", lo=0.0)
        self.bubble_life = _num(bubble_life, "bubble_life", lo=1e-6)
        self.bubble_rise = _num(bubble_rise, "bubble_rise", lo=0.0)
        self.drag = _num(drag, "drag", lo=0.0)
        self.cap = int(_num(cap, "cap", lo=1))
        self.seed = int(seed)
        self._rng = _np.random.default_rng(self.seed)
        self._pos = _np.zeros((0, 3))
        self._vel = _np.zeros((0, 3))
        self._age = _np.zeros(0)
        self._life = _np.zeros(0)
        self._kind = _np.zeros(0, dtype=_np.int8)  # FOAM/SPRAY/BUBBLE
        self.spawned = {"foam": 0, "spray": 0, "bubble": 0}
        self.converted = 0        # spray that landed and became foam
        self.converted_bubbles = 0  # bubbles that reached surface
        self.time = 0.0

    def __len__(self):
        return len(self._pos)

    def __repr__(self):
        s = self.stats()
        return (f"FoamSpray(foam={s['foam']}, spray={s['spray']}, "
                f"bubble={s['bubble']}, spawned={s['spawned']}, "
                f"t={self.time:.2f}s)")

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _pairs(pos, radius):
        """(i, j) neighbour pair arrays, i < j, |xi-xj| < radius.

        Vectorised on purpose: a per-particle Python loop over
        ~15k particles with numpy calls inside is minutes per shot,
        pair accumulation with np.add.at is milliseconds.
        """
        try:
            from scipy.spatial import cKDTree
        except ImportError:
            cKDTree = None
        if cKDTree is not None:
            pairs = cKDTree(pos).query_pairs(radius,
                                             output_type="ndarray")
            if len(pairs) == 0:
                empty = _np.zeros(0, dtype=int)
                return empty, empty
            return pairs[:, 0], pairs[:, 1]
        ii, jj = [], []
        for start in range(0, len(pos), 256):
            chunk = pos[start:start + 256]
            dist2 = _np.sum((chunk[:, None, :] - pos[None, :, :]) ** 2,
                            axis=2)
            rows, cols = _np.nonzero(dist2 < radius ** 2)
            keep = (start + rows) < cols
            ii.append(start + rows[keep])
            jj.append(cols[keep])
        if not ii:
            empty = _np.zeros(0, dtype=int)
            return empty, empty
        return _np.concatenate(ii), _np.concatenate(jj)

    @staticmethod
    def _spacing_of(sim, pos):
        spacing = getattr(sim, "_spacing", None)
        if spacing:
            return float(spacing)
        volume = float(_np.prod(sim.size))
        return (volume / max(len(pos), 1)) ** (1.0 / 3.0)

    @staticmethod
    def _sim_arrays(sim):
        pos = getattr(sim, "_pos", None)
        vel = getattr(sim, "_vel", None)
        if pos is not None and vel is not None:
            return _np.asarray(pos, dtype=float).reshape(-1, 3), \
                _np.asarray(vel, dtype=float).reshape(-1, 3)
        return (_np.asarray(sim.positions(), dtype=float).reshape(-1, 3),
                _np.asarray(sim.velocities(), dtype=float).reshape(-1, 3))

    def potential(self, sim):
        """Per-particle (potential, surface_factor, churn, speed).
        surface_factor 0 = deep interior, 1 = isolated droplet.

        Exposed so a shot can be tuned against numbers, not vibes:
        potential ~1 means "spawn about ``amount`` per second here".
        """
        pos, vel = self._sim_arrays(sim)
        n = len(pos)
        if n == 0:
            empty = _np.zeros(0)
            return empty, _np.zeros(0, dtype=bool), empty, empty
        spacing = self._spacing_of(sim, pos)
        radius = 2.2 * spacing
        i, j = self._pairs(pos, radius)
        counts = (_np.bincount(i, minlength=n)
                  + _np.bincount(j, minlength=n)).astype(float)
        # Interior particle: kernel sphere volume / particle volume.
        expected = 4.0 / 3.0 * math.pi * radius ** 3 / spacing ** 3
        surface_factor = _np.clip(1.0 - counts / expected, 0.0, 1.0)
        # Churn: |v_i - mean neighbour velocity|, pair-accumulated.
        vel_sum = _np.zeros((n, 3))
        if len(i):
            _np.add.at(vel_sum, i, vel[j])
            _np.add.at(vel_sum, j, vel[i])
        has = counts > 0
        mean_vel = _np.zeros((n, 3))
        mean_vel[has] = vel_sum[has] / counts[has][:, None]
        churn = _np.where(has, _np.linalg.norm(vel - mean_vel, axis=1),
                          0.0)
        speed = _np.linalg.norm(vel, axis=1)
        crest = _np.clip(vel[:, 2] / max(self.spray_up, 1e-6), 0.0, 2.0)
        potential = surface_factor * (
            _np.clip(churn / self.churn - 1.0, 0.0, 3.0)
            + 0.5 * crest * _np.clip(speed / self.spray_speed, 0.0, 2.0)
            if self.spray_speed > 0 else
            _np.clip(churn / self.churn - 1.0, 0.0, 3.0))
        return potential, surface_factor, churn, speed

    # -------------------------------------------------------------- spawn
    def spawn_from(self, sim, dt):
        """Spawn foam/spray/bubbles from the sim state over ``dt``.

        Call once per sim step.  Returns (foam_spawned,
        spray_spawned); bubbles spawned are in
        ``stats()["spawned"]["bubble"]``.
        """
        dt = _num(dt, "dt", lo=0.0)
        if dt == 0.0 or len(sim) == 0 or \
                (self.amount == 0.0 and self.bubble_amount == 0.0):
            return 0, 0
        pos, vel = self._sim_arrays(sim)
        potential, surface_factor, churn, speed = self.potential(sim)
        # ~6 spawns/s at potential 1, amount 1: a churned crest lays
        # a visible foam patch without flooding the cap.
        prob = _np.clip(6.0 * self.amount * potential * dt, 0.0, 1.0)
        chosen = _np.nonzero(
            (surface_factor > 0.35)
            & (self._rng.random(len(pos)) < prob))[0]
        # Bubbles: trapped air deep inside -- churned but NOT at the
        # surface (Ihmsen et al. classification by surface factor).
        bubble_potential = (1.0 - surface_factor) * _np.clip(
            churn / self.churn - 1.0, 0.0, 3.0)
        bubble_prob = _np.clip(
            6.0 * self.bubble_amount * bubble_potential * dt, 0.0, 1.0)
        bubble_chosen = _np.nonzero(
            (surface_factor <= 0.35)
            & (self._rng.random(len(pos)) < bubble_prob))[0] \
            if self.bubble_amount > 0 else _np.zeros(0, dtype=int)
        room = self.cap - len(self._pos)
        if room <= 0 or (len(chosen) == 0 and len(bubble_chosen) == 0):
            return 0, 0
        chosen = chosen[:room]
        bubble_chosen = bubble_chosen[:max(0, room - len(chosen))]
        # Spray = fast, upward AND detached (high surface factor);
        # a connected crest sheet lays foam instead.
        is_spray = (vel[chosen, 2] > self.spray_up) \
            & (speed[chosen] > self.spray_speed) \
            & (surface_factor[chosen] > 0.6)
        kinds = _np.where(is_spray, self.SPRAY, self.FOAM) \
            .astype(_np.int8)
        all_chosen = _np.concatenate([chosen, bubble_chosen])
        kinds = _np.concatenate(
            [kinds, _np.full(len(bubble_chosen), self.BUBBLE,
                             dtype=_np.int8)])
        spacing = self._spacing_of(sim, pos)
        jitter = self._rng.normal(0.0, 0.3 * spacing,
                                  (len(all_chosen), 3))
        new_pos = pos[all_chosen] + jitter
        new_vel = vel[all_chosen].copy()
        spray_mask = kinds == self.SPRAY
        # Spray gets a small extra kick along its motion; foam and
        # bubbles inherit the local velocity as-is.
        if spray_mask.any():
            kick = self._rng.normal(
                0.0, 0.15, (int(spray_mask.sum()), 3))
            new_vel[spray_mask] += kick + _np.array([0.0, 0.0, 0.2])
        life = _np.choose(kinds, [self.foam_life, self.spray_life,
                                  self.bubble_life])
        life = life * self._rng.uniform(0.6, 1.4, len(all_chosen))
        self._pos = _np.vstack([self._pos, new_pos])
        self._vel = _np.vstack([self._vel, new_vel])
        self._age = _np.concatenate(
            [self._age, _np.zeros(len(all_chosen))])
        self._life = _np.concatenate([self._life, life])
        self._kind = _np.concatenate([self._kind, kinds])
        foam_n = int((kinds == self.FOAM).sum())
        spray_n = int((kinds == self.SPRAY).sum())
        bubble_n = int((kinds == self.BUBBLE).sum())
        self.spawned["foam"] += foam_n
        self.spawned["spray"] += spray_n
        self.spawned["bubble"] += bubble_n
        return foam_n, spray_n

    # --------------------------------------------------------------- step
    def step(self, dt, sim=None):
        """Advance secondaries.  Pass ``sim`` so foam advects with
        the liquid and spray can land back on it; without a sim,
        foam drifts with its spawn velocity and spray still falls."""
        dt = _num(dt, "dt", lo=0.0)
        if dt == 0.0 or len(self._pos) == 0:
            self.time += dt
            return self
        gravity = _np.array(getattr(sim, "gravity", (0, 0, -9.81)),
                            dtype=float)
        spray = self._kind == self.SPRAY
        bubble = self._kind == self.BUBBLE
        if spray.any():
            self._vel[spray] += gravity * dt
            self._vel[spray] *= math.exp(-self.drag * dt)
        if bubble.any() and (sim is None or not len(sim)):
            # No liquid to ride: buoyancy is reversed gravity.
            self._vel[bubble] -= gravity * dt
            self._vel[bubble] *= math.exp(-2.0 * dt)
        riding = ~spray          # foam + bubbles ride the liquid
        if sim is not None and len(sim) and riding.any():
            liquid_pos, liquid_vel = self._sim_arrays(sim)
            ride_idx = _np.nonzero(riding)[0]
            try:
                from scipy.spatial import cKDTree
                _dist, nearest = cKDTree(liquid_pos).query(
                    self._pos[ride_idx])
            except ImportError:
                nearest = _np.array([
                    int(_np.argmin(_np.sum(
                        (liquid_pos - p) ** 2, axis=1)))
                    for p in self._pos[ride_idx]])
            # Relax toward local liquid velocity; bubbles also
            # relax toward rising at bubble_rise above it.
            target = liquid_vel[nearest].copy()
            is_bubble = self._kind[ride_idx] == self.BUBBLE
            target[is_bubble, 2] += self.bubble_rise
            blend = min(1.0, 8.0 * dt)
            self._vel[ride_idx] += blend * (
                target - self._vel[ride_idx])
        self._pos = self._pos + self._vel * dt
        self._age = self._age + dt
        if sim is not None:
            self._collide(sim)
        keep = self._age < self._life
        if not keep.all():
            self._pos, self._vel = self._pos[keep], self._vel[keep]
            self._age, self._life = self._age[keep], self._life[keep]
            self._kind = self._kind[keep]
        self.time += dt
        return self

    def _collide(self, sim):
        lo = _np.array(sim.origin, dtype=float)
        hi = lo + _np.array(sim.size, dtype=float)
        # Domain box: clamp, kill the into-wall velocity; spray that
        # hits the floor becomes foam.
        for a in range(3):
            below = self._pos[:, a] < lo[a]
            above = self._pos[:, a] > hi[a]
            self._pos[below, a] = lo[a]
            self._pos[above, a] = hi[a]
            self._vel[below | above, a] = 0.0
            if a == 2:
                landed = below & (self._kind == self.SPRAY)
                if landed.any():
                    self._kind[landed] = self.FOAM
                    self._age[landed] = 0.0
                    self._life[landed] = self.foam_life
                    self.converted += int(landed.sum())
        # Obstacle AABBs: push secondaries out along the shallowest
        # axis; spray landing on top becomes foam.
        for obs_lo, obs_hi in getattr(sim, "obstacles", []):
            inside = _np.all((self._pos > obs_lo)
                             & (self._pos < obs_hi), axis=1)
            if not inside.any():
                continue
            rows = _np.nonzero(inside)[0]
            depth_lo = self._pos[rows] - _np.array(obs_lo)
            depth_hi = _np.array(obs_hi) - self._pos[rows]
            # never push through a domain-wall-coincident face
            for a in range(3):
                if obs_lo[a] <= lo[a] + 1e-9:
                    depth_lo[:, a] = _np.inf
                if obs_hi[a] >= hi[a] - 1e-9:
                    depth_hi[:, a] = _np.inf
            axis = _np.argmin(_np.minimum(depth_lo, depth_hi), axis=1)
            for n, row in enumerate(rows):
                a = int(axis[n])
                on_top = depth_lo[n, a] >= depth_hi[n, a]
                self._pos[row, a] = obs_hi[a] if on_top else obs_lo[a]
                self._vel[row, a] = 0.0
                if a == 2 and on_top \
                        and self._kind[row] == self.SPRAY:
                    self._kind[row] = self.FOAM
                    self._age[row] = 0.0
                    self._life[row] = self.foam_life
                    self.converted += 1
        # Bubbles reaching the surface -> foam: few liquid
        # neighbours within the kernel radius means surface/air.
        bubbles = _np.nonzero((self._kind == self.BUBBLE)
                              & (self._age > 0.1))[0]
        if len(bubbles) and len(sim):
            liquid_pos, _vel = self._sim_arrays(sim)
            spacing = self._spacing_of(sim, liquid_pos)
            radius = 2.2 * spacing
            expected = 4.0 / 3.0 * math.pi * radius ** 3 \
                / spacing ** 3
            try:
                from scipy.spatial import cKDTree
                counts = _np.array([
                    len(hits) for hits in cKDTree(liquid_pos)
                    .query_ball_point(self._pos[bubbles], radius)])
            except ImportError:
                d2 = _np.sum((self._pos[bubbles][:, None, :]
                              - liquid_pos[None]) ** 2, axis=2)
                counts = (d2 < radius ** 2).sum(axis=1)
            surfaced = bubbles[counts < 0.35 * expected]
            if len(surfaced):
                self._kind[surfaced] = self.FOAM
                self._age[surfaced] = 0.0
                self._life[surfaced] = self.foam_life
                self.converted_bubbles += int(len(surfaced))
        # Spray falling back onto the liquid surface -> foam.
        falling = _np.nonzero((self._kind == self.SPRAY)
                              & (self._vel[:, 2] < 0)
                              & (self._age > 0.12))[0]
        if len(falling) and len(sim):
            liquid_pos, _vel = self._sim_arrays(sim)
            spacing = self._spacing_of(sim, liquid_pos)
            try:
                from scipy.spatial import cKDTree
                dist, _nearest = cKDTree(liquid_pos).query(
                    self._pos[falling])
            except ImportError:
                dist = _np.array([
                    float(_np.min(_np.linalg.norm(liquid_pos - p, axis=1)))
                    for p in self._pos[falling]])
            landed = falling[dist < 1.5 * spacing]
            if len(landed):
                self._kind[landed] = self.FOAM
                self._age[landed] = 0.0
                self._life[landed] = self.foam_life
                self.converted += int(len(landed))

    # --------------------------------------------------------------- read
    _KIND_CODES = {"foam": 0, "spray": 1, "bubble": 2}

    def _mask(self, kind):
        if kind not in self._KIND_CODES:
            raise ValueError(
                f"kind must be 'foam', 'spray' or 'bubble', "
                f"got {kind!r}")
        return self._kind == self._KIND_CODES[kind]

    def positions(self, kind=None):
        """[(x, y, z), ...]; kind = 'foam', 'spray', 'bubble' or
        None (all)."""
        if kind is None:
            return [tuple(p) for p in self._pos.tolist()]
        return [tuple(p) for p in self._pos[self._mask(kind)].tolist()]

    def velocities(self, kind=None):
        if kind is None:
            return [tuple(v) for v in self._vel.tolist()]
        return [tuple(v) for v in self._vel[self._mask(kind)].tolist()]

    def stats(self):
        foam = int((self._kind == self.FOAM).sum())
        spray = int((self._kind == self.SPRAY).sum())
        bubble = int((self._kind == self.BUBBLE).sum())
        speeds = _np.linalg.norm(self._vel, axis=1) if len(self._pos) \
            else _np.zeros(0)
        return {"foam": foam, "spray": spray, "bubble": bubble,
                "total": foam + spray + bubble,
                "spawned": dict(self.spawned),
                "converted_spray_to_foam": self.converted,
                "converted_bubble_to_foam": self.converted_bubbles,
                "mean_speed": float(speeds.mean()) if len(speeds) else 0.0,
                "time": self.time}

    def save_ply(self, path):
        """ASCII PLY points with velocity + type (0 foam, 1 spray,
        2 bubble)."""
        lines = ["ply", "format ascii 1.0",
                 f"element vertex {len(self._pos)}",
                 "property float x", "property float y",
                 "property float z", "property float vx",
                 "property float vy", "property float vz",
                 "property uchar type", "end_header"]
        for p, v, kind in zip(self._pos.tolist(), self._vel.tolist(),
                              self._kind.tolist()):
            lines.append(" ".join(f"{c:.6g}" for c in (*p, *v))
                         + f" {int(kind)}")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
        return path
