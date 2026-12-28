"""ashen_easy Freestyle line art -- Blender-style NPR outlines, easy API.

    from freestyle import line_art
    from scene_graph import box_mesh, sphere_mesh

    art = line_art([box_mesh("Cube", size=(1.4, 1.4, 1.4)),
                    {"mesh": sphere_mesh("Ball", radius=0.8), "at": (1.8, 0, 0)}],
                   style="toon", width=960, height=720)
    art.render_png("ink.png", fill=True)     # flat-shaded faces + strokes
    # per-face materials: face_materials=[0,1,...] on the mesh (or the dict
    # item) gives material_boundary edges; fill uses each material slot's
    # colour, overridable via material_colors={0: "#c0392b", "blue": ...}
    art.save_svg("ink.svg")                  # real vector paths
    print(art.counts())                      # strokes / segments per edge type

How it works (real geometry, no image-space edge guessing):
  * Vertices are welded by position (box_mesh split corners still join up),
    every mesh edge is classified: silhouette (front/back face pair),
    contour (silhouette or front-facing border), border (one face),
    crease (face-normal angle >= the line set's crease_angle, tagged
    ridge=convex / valley=concave), material_boundary, edge_mark.
  * Hidden-line removal ray-casts samples along each selected edge against
    a BVH of every triangle, then bisects each visible/hidden transition so
    occlusion cuts land on the occluder silhouette, not the sample grid.
    Occluded parts are cut out (or kept as a separate dashed "hidden" line
    set, CAD-style). Strokes carry .materials (the face materials they
    border), so a material-boundary stroke knows which materials it splits.
  * Surviving pieces are chained end-to-end into strokes, then rasterised
    with round caps, dashes, taper and depth-scaled thickness, or exported
    as SVG paths.

Line sets mirror Blender Freestyle: each LineSet picks edge types +
visibility ("visible" / "hidden" / "all") and carries its own LineStyle.
Presets: ink, toon, blueprint, hidden_dashed, silhouette, crease.
Stdlib-only at import; numpy/PIL are imported lazily by render_png().
Honest limits: no suggestive contours or external-contour view map (needs
curvature / full view-map topology); chaining is geometric, so a stroke can
turn at a junction instead of following Freestyle's chaining rules.
"""
from __future__ import annotations

import math

__all__ = [
    "line_art", "LineArt", "LineSet", "LineStyle", "LineCamera", "Stroke",
    "EDGE_TYPES", "PRESETS", "classify_edges", "cheat_sheet",
]

EDGE_TYPES = ("silhouette", "contour", "border", "crease", "ridge",
              "valley", "material_boundary", "edge_mark")
VISIBILITIES = ("visible", "hidden", "all")
_NAMED = {"black": (0, 0, 0), "white": (1, 1, 1), "ink": (0.05, 0.05, 0.08),
          "blue": (0.1, 0.25, 0.9), "red": (0.85, 0.1, 0.1),
          "grey": (0.45, 0.45, 0.45), "gray": (0.45, 0.45, 0.45)}


# --------------------------------------------------------------------------
# small vector helpers (tuples, no numpy at import)
# --------------------------------------------------------------------------
def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])
def _len(a): return math.sqrt(_dot(a, a))
def _norm(a):
    n = _len(a)
    if n < 1e-12:
        raise ValueError(f"zero-length vector {a!r}; check camera/mesh input")
    return _mul(a, 1.0 / n)
def _lerp(a, b, t): return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def _color(value, what="color"):
    if isinstance(value, str):
        v = value.strip().lower()
        if v in _NAMED:
            return _NAMED[v]
        if v.startswith("#") and len(v) in (4, 7):
            h = v[1:]
            if len(h) == 3:
                h = "".join(c * 2 for c in h)
            return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
        raise ValueError(f"unknown {what} {value!r}; use '#rrggbb' or "
                         f"one of {sorted(_NAMED)}")
    rgb = tuple(float(c) for c in value)
    if len(rgb) != 3 or not all(0.0 <= c <= 1.0 for c in rgb):
        raise ValueError(f"{what} must be three 0..1 numbers, got {value!r}")
    return rgb


# --------------------------------------------------------------------------
# camera
# --------------------------------------------------------------------------
class LineCamera:
    """Perspective (fov) or orthographic camera, Z-up world, metres."""

    def __init__(self, eye=(4.5, -6.5, 3.2), target=(0, 0, 0.7),
                 up=(0, 0, 1), fov=40.0, ortho=False, ortho_scale=4.0):
        self.eye = tuple(float(v) for v in eye)
        self.target = tuple(float(v) for v in target)
        if _len(_sub(self.target, self.eye)) < 1e-9:
            raise ValueError("camera eye and target are the same point; "
                             "move eye away, e.g. eye=(4, -7, 3)")
        if not 1 < float(fov) < 175:
            raise ValueError(f"fov must be 1..175 degrees, got {fov!r}")
        if float(ortho_scale) <= 0:
            raise ValueError(f"ortho_scale must be > 0, got {ortho_scale!r}")
        self.fov, self.ortho = float(fov), bool(ortho)
        self.ortho_scale = float(ortho_scale)
        self.forward = _norm(_sub(self.target, self.eye))
        right = _cross(self.forward, tuple(float(v) for v in up))
        if _len(right) < 1e-9:                      # looking straight down/up
            right = _cross(self.forward, (0, 1, 0))
        self.right = _norm(right)
        self.up = _cross(self.right, self.forward)

    def project(self, point, width, height):
        """World point -> (x_px, y_px, depth_along_forward)."""
        rel = _sub(point, self.eye)
        depth = _dot(rel, self.forward)
        if self.ortho:
            scale = height / self.ortho_scale
        else:
            scale = (height / 2) / math.tan(math.radians(self.fov) / 2) \
                / max(depth, 1e-6)
        return (width / 2 + _dot(rel, self.right) * scale,
                height / 2 - _dot(rel, self.up) * scale, depth)

    def ray_to(self, point):
        """(origin, unit direction, distance) of the view ray hitting point."""
        if self.ortho:
            back = max(100.0, _len(_sub(point, self.eye)) * 2)
            return _sub(point, _mul(self.forward, back)), self.forward, back
        rel = _sub(point, self.eye)
        return self.eye, _norm(rel), _len(rel)


# --------------------------------------------------------------------------
# line style / line set (Blender Freestyle vocabulary)
# --------------------------------------------------------------------------
class LineStyle:
    """Stroke look: color, thickness px, alpha, dash=(on,off) px or None,
    taper=(start,end) thickness factors along the stroke, depth_scale
    (0=constant px, 1=full perspective thinning with distance)."""

    def __init__(self, color="ink", thickness=2.5, alpha=1.0, dash=None,
                 taper=(1.0, 1.0), depth_scale=0.0):
        self.color = _color(color, "line color")
        if float(thickness) <= 0:
            raise ValueError(f"thickness must be > 0 px, got {thickness!r}")
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError(f"alpha must be 0..1, got {alpha!r}")
        self.thickness, self.alpha = float(thickness), float(alpha)
        if dash is not None:
            dash = tuple(float(d) for d in dash)
            if len(dash) != 2 or min(dash) <= 0:
                raise ValueError(f"dash must be (on_px, off_px) > 0, got {dash!r}")
        self.dash = dash
        taper = tuple(float(t) for t in taper)
        if len(taper) != 2 or min(taper) < 0:
            raise ValueError(f"taper must be (start, end) >= 0, got {taper!r}")
        self.taper = taper
        if not 0.0 <= float(depth_scale) <= 1.0:
            raise ValueError(f"depth_scale must be 0..1, got {depth_scale!r}")
        self.depth_scale = float(depth_scale)


class LineSet:
    """One Freestyle line set: which edges, which visibility, which style.

    edge_types: subset of EDGE_TYPES ('crease' uses crease_angle, the
    minimum angle between adjacent face normals, in degrees).
    objects: optional iterable of object names to restrict this set to.
    """

    def __init__(self, name="LineSet", edge_types=("silhouette", "border",
                                                   "crease"),
                 style=None, visibility="visible", crease_angle=30.0,
                 objects=None):
        bad = [t for t in edge_types if t not in EDGE_TYPES]
        if bad or not edge_types:
            raise ValueError(f"edge_types must be a non-empty subset of "
                             f"{EDGE_TYPES}, got {tuple(edge_types)!r}")
        if visibility not in VISIBILITIES:
            raise ValueError(f"visibility must be one of {VISIBILITIES}, "
                             f"got {visibility!r}")
        if not 0.0 < float(crease_angle) <= 180.0:
            raise ValueError(f"crease_angle must be 0..180, got {crease_angle!r}")
        self.name = str(name)
        self.edge_types = tuple(edge_types)
        self.style = style if isinstance(style, LineStyle) \
            else LineStyle(**(style or {}))
        self.visibility = visibility
        self.crease_angle = float(crease_angle)
        self.objects = set(objects) if objects is not None else None


def _preset_sets(name):
    ink = LineStyle(color="ink", thickness=2.5)
    presets = {
        "ink": [LineSet("Ink", ("silhouette", "border", "crease",
                                "material_boundary", "edge_mark"), ink)],
        "toon": [LineSet("Outline", ("silhouette", "border"),
                         LineStyle(thickness=4.5)),
                 LineSet("Detail", ("crease", "material_boundary",
                                    "edge_mark"),
                         LineStyle(thickness=1.8))],
        "blueprint": [LineSet("Blueprint",
                              ("silhouette", "border", "crease",
                               "material_boundary", "edge_mark"),
                              LineStyle(color="white", thickness=2.0))],
        "hidden_dashed": [
            LineSet("Visible", ("silhouette", "border", "crease"),
                    LineStyle(thickness=2.5)),
            LineSet("Hidden", ("silhouette", "border", "crease"),
                    LineStyle(color="grey", thickness=1.6, dash=(7, 5),
                              alpha=0.85), visibility="hidden")],
        "silhouette": [LineSet("Silhouette", ("contour",),
                               LineStyle(thickness=3.5))],
        "crease": [LineSet("Crease", ("crease", "border", "edge_mark"),
                           LineStyle(thickness=2.0))],
    }
    if name not in presets:
        raise ValueError(f"unknown style {name!r}; use one of "
                         f"{sorted(presets)} or pass line_sets=[LineSet(...)]")
    return presets[name]


PRESETS = ("ink", "toon", "blueprint", "hidden_dashed", "silhouette",
           "crease")


# --------------------------------------------------------------------------
# mesh input normalisation
# --------------------------------------------------------------------------
def _slot_colors(mesh):
    """{slot_index: color, slot_name: color} from IndexedMesh material_slots."""
    out = {}
    for i, slot in enumerate(getattr(mesh, "material_slots", None) or ()):
        spec = getattr(slot, "material", None)
        color = spec.get("color") if isinstance(spec, dict) else None
        if color is not None:
            out[i] = color
            name = getattr(slot, "name", None)
            if name:
                out.setdefault(name, color)
    return out


def _mesh_parts(item, index):
    """-> (name, vertices, faces, face_materials, marked_edges, fill_color,
    explicit_material_colors, slot_material_colors)"""
    if hasattr(item, "evaluate") and hasattr(item, "objects"):
        raise ValueError("pass a SceneGraph itself to line_art(), not in a list")
    offset, marked, fill = (0.0, 0.0, 0.0), (), None
    matrix, mat_colors, slot_colors, mats_override = None, {}, {}, None
    if isinstance(item, dict):
        mesh = item.get("mesh", item)
        offset = tuple(float(v) for v in item.get("at", item.get(
            "location", offset)))
        marked = item.get("marked_edges", ())
        fill = item.get("color", item.get("fill"))
        name = item.get("name")
        mats_override = item.get("face_materials", item.get("materials"))
        mat_colors = dict(item.get("material_colors") or {})
        if isinstance(mesh, dict):
            verts, faces = mesh["vertices"], mesh["faces"]
            mats = mesh.get("face_materials", mesh.get("materials"))
            name = name or mesh.get("name", f"Mesh{index}")
            marked = marked or mesh.get("marked_edges", ())
            mat_colors = {**(mesh.get("material_colors") or {}), **mat_colors}
        else:
            verts, faces = mesh.vertices, mesh.faces
            mats = getattr(mesh, "face_materials", None)
            name = name or getattr(mesh, "name", f"Mesh{index}")
            slot_colors = _slot_colors(mesh)
    elif isinstance(item, (list, tuple)) and len(item) == 2 \
            and not hasattr(item, "vertices"):
        verts, faces, mats, name = item[0], item[1], None, f"Mesh{index}"
    else:                                            # IndexedMesh-like
        name = getattr(item, "name", f"Mesh{index}")
        marked = getattr(item, "marked_edges", ())
        matrix = getattr(item, "matrix", None)       # EvaluatedObject
        src = item.mesh if hasattr(item, "mesh") \
            and hasattr(item.mesh, "vertices") else item
        verts, faces = src.vertices, src.faces
        mats = getattr(src, "face_materials", None)
        slot_colors = _slot_colors(src)
    if matrix is not None:
        verts = [tuple(sum(matrix[r][c] * p[c] for c in range(3))
                       + matrix[r][3] for r in range(3)) for p in verts]
    verts = [_add(tuple(float(v) for v in p), offset) for p in verts]
    faces = [tuple(int(i) for i in f) for f in faces]
    if not verts or not faces or any(len(f) < 3 for f in faces):
        raise ValueError(f"mesh {name!r} needs vertices and faces of >= 3 "
                         "corners; e.g. box_mesh('Cube')")
    if mats_override is not None:
        mats = mats_override
    if mats is None:
        mats = [0] * len(faces)
    mats = [0 if m is None else m for m in mats]
    if len(mats) != len(faces):
        raise ValueError(f"mesh {name!r}: face_materials has {len(mats)} "
                         f"entries for {len(faces)} faces; pass one material "
                         "id (int or name) per face")
    try:
        set(mats)
    except TypeError:
        raise ValueError(f"mesh {name!r}: face_materials entries must be "
                         f"hashable ids (int or name), got {mats!r}") from None
    return str(name), verts, faces, mats, marked, fill, mat_colors, slot_colors


def _scene_items(meshes):
    if hasattr(meshes, "evaluate") and hasattr(meshes, "objects"):
        return list(meshes.evaluate())               # SceneGraph
    if isinstance(meshes, dict) or hasattr(meshes, "vertices"):
        return [meshes]
    return list(meshes)


# --------------------------------------------------------------------------
# edge classification
# --------------------------------------------------------------------------
class _Edge:
    __slots__ = ("obj", "a", "b", "types", "dihedral", "faces", "materials")

    def __init__(self, obj, a, b):
        self.obj, self.a, self.b = obj, a, b
        self.types, self.dihedral, self.faces = set(), 0.0, []
        self.materials = set()


def _classify(name, verts, faces, mats, marked, camera):
    """Weld by position, build edges, tag types. Returns (edges, triangles,
    welded_verts, face_info) where face_info=(normal, centroid, mat)."""
    weld, welded, remap = {}, [], []
    for p in verts:
        key = tuple(round(c, 6) for c in p)
        if key not in weld:
            weld[key] = len(welded)
            welded.append(p)
        remap.append(weld[key])
    wfaces = []
    for face in faces:
        wf = []
        for i in face:                               # drop weld-collapsed dupes
            if remap[i] not in wf:
                wf.append(remap[i])
        if len(wf) >= 3:
            wfaces.append(tuple(wf))
    normals, centroids, facing = [], [], []
    for wf in wfaces:
        pts = [welded[i] for i in wf]
        n = [0.0, 0.0, 0.0]                          # Newell normal
        for i in range(len(pts)):
            p, q = pts[i], pts[(i + 1) % len(pts)]
            n[0] += (p[1] - q[1]) * (p[2] + q[2])
            n[1] += (p[2] - q[2]) * (p[0] + q[0])
            n[2] += (p[0] - q[0]) * (p[1] + q[1])
        normals.append(_norm(tuple(n)) if _len(tuple(n)) > 1e-12
                       else (0.0, 0.0, 1.0))
        c = tuple(sum(p[i] for p in pts) / len(pts) for i in range(3))
        centroids.append(c)
        view = _sub(camera.eye, c) if not camera.ortho \
            else _mul(camera.forward, -1.0)
        facing.append(_dot(normals[-1], view) > 0)
    marked_welded = set()
    for pair in marked or ():
        a, b = int(pair[0]), int(pair[1])
        if 0 <= a < len(remap) and 0 <= b < len(remap):
            marked_welded.add(tuple(sorted((remap[a], remap[b]))))
    edges = {}
    for fi, wf in enumerate(wfaces):
        for i in range(len(wf)):
            key = tuple(sorted((wf[i], wf[(i + 1) % len(wf)])))
            edges.setdefault(key, _Edge(name, welded[key[0]],
                                        welded[key[1]])).faces.append(fi)
    for key, e in edges.items():
        if len(e.faces) == 1:
            e.types.add("border")
            if facing[e.faces[0]]:
                e.types.add("contour")
        e.materials = {mats[f] for f in e.faces}
        if len(e.materials) > 1:
            e.types.add("material_boundary")
        if key in marked_welded:
            e.types.add("edge_mark")
        for i in range(len(e.faces)):
            for j in range(i + 1, len(e.faces)):
                f1, f2 = e.faces[i], e.faces[j]
                if facing[f1] != facing[f2]:
                    e.types.update(("silhouette", "contour"))
                cosang = max(-1.0, min(1.0, _dot(normals[f1], normals[f2])))
                e.dihedral = max(e.dihedral, math.degrees(math.acos(cosang)))
                mid = _mul(_add(e.a, e.b), 0.5)
                s1 = _dot(_sub(centroids[f1], mid), normals[f2])
                s2 = _dot(_sub(centroids[f2], mid), normals[f1])
                if s1 < -1e-9 and s2 < -1e-9:
                    e.types.add("ridge")
                elif s1 > 1e-9 and s2 > 1e-9:
                    e.types.add("valley")
    triangles = []
    for fi, wf in enumerate(wfaces):                 # fan triangulation
        for i in range(1, len(wf) - 1):
            triangles.append((welded[wf[0]], welded[wf[i]],
                              welded[wf[i + 1]], normals[fi], mats[fi], name))
    face_info = list(zip(normals, centroids, mats))
    return list(edges.values()), triangles, face_info


def classify_edges(meshes, camera=None, crease_angle=30.0):
    """All classified edges as dicts (inspection / debugging / tests).

    'crease' is tagged when dihedral_deg >= crease_angle (same rule a
    LineSet uses); ridge/valley are the geometric convex/concave sign.
    'materials' lists the face-material ids the edge borders (>1 means
    material_boundary)."""
    if not 0.0 < float(crease_angle) <= 180.0:
        raise ValueError(f"crease_angle must be 0..180, got {crease_angle!r}")
    camera = camera or LineCamera()
    out = []
    for i, item in enumerate(_scene_items(meshes)):
        name, verts, faces, mats, marked, _, _mc, _sc = _mesh_parts(item, i)
        edges, _, _ = _classify(name, verts, faces, mats, marked, camera)
        for e in edges:
            types = set(e.types)
            if len(e.faces) >= 2 and e.dihedral >= float(crease_angle):
                types.add("crease")
            out.append({"object": e.obj, "a": e.a, "b": e.b,
                        "types": sorted(types), "dihedral_deg": e.dihedral,
                        "faces": len(e.faces),
                        "materials": sorted(e.materials, key=str)})
    return out


# --------------------------------------------------------------------------
# BVH ray casting for hidden-line removal
# --------------------------------------------------------------------------
class _BVH:
    def __init__(self, triangles):
        self.tris = triangles
        self.nodes = []                              # (lo, hi, left, right, ids)
        if triangles:
            self._build(list(range(len(triangles))))

    def _build(self, ids):
        lo = tuple(min(min(self.tris[i][v][c] for v in range(3)) for i in ids)
                   for c in range(3))
        hi = tuple(max(max(self.tris[i][v][c] for v in range(3)) for i in ids)
                   for c in range(3))
        node = len(self.nodes)
        self.nodes.append([lo, hi, -1, -1, ids if len(ids) <= 8 else None])
        if len(ids) > 8:
            axis = max(range(3), key=lambda c: hi[c] - lo[c])
            ids.sort(key=lambda i: sum(self.tris[i][v][axis]
                                       for v in range(3)))
            mid = len(ids) // 2
            self.nodes[node][2] = self._build(ids[:mid])
            self.nodes[node][3] = self._build(ids[mid:])
        return node

    def occluded(self, origin, direction, max_dist):
        """True if any triangle is hit before max_dist (epsilon-shrunk)."""
        if not self.nodes:
            return False
        inv = tuple(1.0 / d if abs(d) > 1e-12 else math.inf
                    for d in direction)
        stack = [0]
        while stack:
            lo, hi, left, right, ids = self.nodes[stack.pop()]
            t0, t1 = 0.0, max_dist
            for c in range(3):
                a = (lo[c] - origin[c]) * inv[c]
                b = (hi[c] - origin[c]) * inv[c]
                t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
                if t0 > t1:
                    break
            else:
                if ids is not None:
                    for i in ids:
                        if self._hit(self.tris[i], origin, direction,
                                     max_dist):
                            return True
                else:
                    stack += [left, right]
        return False

    @staticmethod
    def _hit(tri, origin, direction, max_dist):
        a, b, c = tri[0], tri[1], tri[2]
        e1, e2 = _sub(b, a), _sub(c, a)
        p = _cross(direction, e2)
        det = _dot(e1, p)
        if abs(det) < 1e-12:
            return False
        inv = 1.0 / det
        tvec = _sub(origin, a)
        u = _dot(tvec, p) * inv
        if u < -1e-9 or u > 1 + 1e-9:
            return False
        q = _cross(tvec, e1)
        v = _dot(direction, q) * inv
        if v < -1e-9 or u + v > 1 + 1e-9:
            return False
        t = _dot(e2, q) * inv
        return 1e-9 < t < max_dist


def _visible_intervals(edge, camera, bvh, width, height):
    """Sample the edge, then bisect each visible/hidden transition so the
    cut sits on the occluder's silhouette (sub-sample accuracy), not on
    the sample grid. Returns [(t0, t1, visible), ...] merged intervals."""
    pa = camera.project(edge.a, width, height)
    pb = camera.project(edge.b, width, height)
    px = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
    n = max(3, min(81, int(px / 6) + 1))

    def visible_at(t):
        point = _lerp(edge.a, edge.b, t)
        origin, direction, dist = camera.ray_to(point)
        eps = 1e-4 + dist * 2e-4                     # ignore the edge itself
        return not bvh.occluded(origin, direction, dist - eps)

    flags = [visible_at((i + 0.5) / n) for i in range(n)]
    bounds = [0.0]
    for i in range(1, n):
        if flags[i] == flags[i - 1]:
            continue
        lo, hi = (i - 0.5) / n, (i + 0.5) / n        # transition inside
        for _ in range(7):                           # ~1/128 of a cell
            mid = (lo + hi) / 2
            if visible_at(mid) == flags[i - 1]:
                lo = mid
            else:
                hi = mid
        bounds.append((lo + hi) / 2)
    bounds.append(1.0)
    runs = [flags[0]]
    for i in range(1, n):
        if flags[i] != flags[i - 1]:
            runs.append(flags[i])
    return [(bounds[i], bounds[i + 1], runs[i]) for i in range(len(runs))]


# --------------------------------------------------------------------------
# strokes + chaining
# --------------------------------------------------------------------------
class Stroke:
    """One chained polyline: points2d px, points3d, types, style, object."""

    __slots__ = ("points2d", "points3d", "types", "style", "object",
                 "line_set", "depths", "materials")

    def __init__(self, points2d, points3d, types, style, obj, line_set,
                 depths, materials=()):
        self.points2d, self.points3d = points2d, points3d
        self.types, self.style = frozenset(types), style
        self.object, self.line_set, self.depths = obj, line_set, depths
        self.materials = frozenset(materials)

    @property
    def length_px(self):
        return sum(math.hypot(b[0] - a[0], b[1] - a[1])
                   for a, b in zip(self.points2d, self.points2d[1:]))

    def __repr__(self):
        return (f"Stroke({self.object!r} {sorted(self.types)} "
                f"{len(self.points2d)}pts {self.length_px:.0f}px)")


def _chain(segments, style, line_set_name):
    """segments: (a3, b3, a2, b2, types, obj, depth_a, depth_b, materials).
    Greedy end-to-end chaining per object; branches start new strokes."""
    def key(p):
        return tuple(round(c, 5) for c in p)
    adjacency = {}
    for i, s in enumerate(segments):
        adjacency.setdefault((s[5], key(s[0])), []).append(i)
        adjacency.setdefault((s[5], key(s[1])), []).append(i)
    used, strokes = [False] * len(segments), []

    def walk(start, forward):
        chain = [start]
        used[start] = True
        while True:
            s = segments[chain[-1]]
            end = s[1] if forward else s[0]
            nxt = [i for i in adjacency.get((s[5], key(end)), [])
                   if not used[i]]
            if not nxt:
                return chain
            # prefer the straightest continuation at a junction
            d = _norm(_sub(s[1], s[0])) if forward else _norm(_sub(s[0], s[1]))
            def straight(i):
                t = segments[i]
                td = _sub(t[1], t[0]) if key(t[0]) == key(end) \
                    else _sub(t[0], t[1])
                return _dot(d, _norm(td)) if _len(td) > 1e-12 else -2
            pick = max(nxt, key=straight)
            used[pick] = True
            chain.append(pick)
            t = segments[pick]
            forward = key(t[0]) == key(end)
            # re-orient stored segment so chain order is head->tail
            if not forward:
                segments[pick] = (t[1], t[0], t[3], t[2], t[4], t[5],
                                  t[7], t[6], t[8])
                forward = True

    order = sorted(range(len(segments)),
                   key=lambda i: min(len(adjacency[(segments[i][5],
                                                    key(segments[i][0]))]),
                                     len(adjacency[(segments[i][5],
                                                    key(segments[i][1]))])))
    for start in order:
        if used[start]:
            continue
        chain = walk(start, True)
        # extend backwards from the head if it is not a dead end already
        head = segments[chain[0]]
        if any(not used[i] for i in adjacency.get((head[5], key(head[0])), [])):
            extra = []                       # manual backward extension
            cur = head
            while True:
                cand = [i for i in adjacency.get((cur[5], key(cur[0])), [])
                        if not used[i]]
                if not cand:
                    break
                pick = cand[0]
                used[pick] = True
                t = segments[pick]
                if key(t[1]) != key(cur[0]):         # orient tail->head
                    t = (t[1], t[0], t[3], t[2], t[4], t[5], t[7], t[6], t[8])
                    segments[pick] = t
                extra.append(pick)
                cur = t
            chain = extra[::-1] + chain
        pts3, pts2, depths, types, mats = [], [], [], set(), set()
        for i in chain:
            s = segments[i]
            types |= s[4]
            mats |= s[8]
            if not pts3:
                pts3.append(s[0]); pts2.append(s[2]); depths.append(s[6])
            pts3.append(s[1]); pts2.append(s[3]); depths.append(s[7])
        if len(pts2) >= 2:
            strokes.append(Stroke(pts2, pts3, types, style,
                                  segments[chain[0]][5], line_set_name,
                                  depths, mats))
    return strokes


# --------------------------------------------------------------------------
# result: render PNG / SVG
# --------------------------------------------------------------------------
class LineArt:
    def __init__(self, strokes, camera, width, height, triangles, stats,
                 fill_colors=None, material_colors=None):
        self.strokes, self.camera = strokes, camera
        self.width, self.height = width, height
        self._triangles, self._stats = triangles, stats
        self.fill_colors = fill_colors or {}
        self.material_colors = material_colors or {}

    def counts(self):
        by_type, by_material = {}, {}
        for s in self.strokes:
            for t in s.types:
                by_type[t] = by_type.get(t, 0) + 1
            for m in s.materials:
                by_material[str(m)] = by_material.get(str(m), 0) + 1
        return {"strokes": len(self.strokes),
                "strokes_by_material": by_material,
                "points": sum(len(s.points2d) for s in self.strokes),
                "length_px": round(sum(s.length_px for s in self.strokes), 1),
                "strokes_by_type": by_type, **self._stats}

    def render(self, background=(1, 1, 1), fill=False, fill_colors=None,
               material_colors=None, light_dir=(-0.45, -0.55, 0.7)):
        """-> numpy float RGB array (height, width, 3) in 0..1.
        fill=True flat-shades front faces (painter) under the strokes;
        fill_colors maps object name -> color, material_colors maps a
        face-material id/name -> color and wins per face (material slot
        colours are picked up automatically)."""
        import numpy as np
        img = np.ones((self.height, self.width, 3)) * np.array(
            _color(background, "background"))
        if fill:
            self._fill(img, {**self.fill_colors, **(fill_colors or {})},
                       {**self.material_colors, **(material_colors or {})},
                       _norm(light_dir))
        for stroke in self.strokes:
            self._draw(img, stroke)
        return np.clip(img, 0, 1)

    def _fill(self, img, fill_colors, material_colors, light):
        import numpy as np
        tris = []
        for a, b, c, normal, mat, name in self._triangles:
            view = _sub(self.camera.eye, a) if not self.camera.ortho \
                else _mul(self.camera.forward, -1.0)
            if _dot(normal, view) <= 0:
                continue                             # back face
            pts = [self.camera.project(p, self.width, self.height)
                   for p in (a, b, c)]
            base = _color(material_colors.get(
                (name, mat), material_colors.get(
                    mat, fill_colors.get(name, (0.82, 0.80, 0.76)))),
                "fill color")
            shade = 0.45 + 0.55 * max(0.0, _dot(normal, light))
            tris.append((sum(p[2] for p in pts) / 3, pts,
                         tuple(min(1.0, v * shade * 1.25) for v in base)))
        for _depth, pts, rgb in sorted(tris, key=lambda t: -t[0]):
            (x0, y0, _), (x1, y1, _), (x2, y2, _) = pts
            lo_x, hi_x = max(0, int(min(x0, x1, x2))), \
                min(self.width - 1, int(max(x0, x1, x2)) + 1)
            lo_y, hi_y = max(0, int(min(y0, y1, y2))), \
                min(self.height - 1, int(max(y0, y1, y2)) + 1)
            if lo_x > hi_x or lo_y > hi_y:
                continue
            ys, xs = np.mgrid[lo_y:hi_y + 1, lo_x:hi_x + 1]
            den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(den) < 1e-9:
                continue
            w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / den
            w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / den
            mask = (w0 >= -0.01) & (w1 >= -0.01) & (w0 + w1 <= 1.01)
            img[lo_y:hi_y + 1, lo_x:hi_x + 1][mask] = rgb

    def _draw(self, img, stroke):
        import numpy as np
        style = stroke.style
        total = max(stroke.length_px, 1e-9)
        depths = [d for d in stroke.depths if d > 0] or [1.0]
        ref_depth = sorted(depths)[len(depths) // 2]
        arc = 0.0
        cum = [0.0]
        for a, b in zip(stroke.points2d, stroke.points2d[1:]):
            cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        for i in range(len(stroke.points2d) - 1):
            (ax, ay), (bx, by) = stroke.points2d[i], stroke.points2d[i + 1]
            seg_len = math.hypot(bx - ax, by - ay)
            if seg_len < 1e-9:
                continue
            thick = []
            for j, depth in ((i, stroke.depths[i]),
                             (i + 1, stroke.depths[i + 1])):
                frac = cum[j] / total        # taper by arc length
                t = style.thickness * (style.taper[0]
                                       + (style.taper[1] - style.taper[0])
                                       * frac)
                if style.depth_scale and depth > 0:
                    t *= (ref_depth / depth) ** style.depth_scale
                thick.append(max(t, 0.2))
            pad = max(thick) / 2 + 1.5
            lo_x, hi_x = max(0, int(min(ax, bx) - pad)), \
                min(self.width - 1, int(max(ax, bx) + pad) + 1)
            lo_y, hi_y = max(0, int(min(ay, by) - pad)), \
                min(self.height - 1, int(max(ay, by) + pad) + 1)
            if lo_x > hi_x or lo_y > hi_y:
                arc += seg_len
                continue
            ys, xs = np.mgrid[lo_y:hi_y + 1, lo_x:hi_x + 1].astype(float)
            t = np.clip(((xs - ax) * (bx - ax) + (ys - ay) * (by - ay))
                        / (seg_len ** 2), 0, 1)
            dist = np.hypot(xs - (ax + t * (bx - ax)),
                            ys - (ay + t * (by - ay)))
            half = (thick[0] + (thick[1] - thick[0]) * t) / 2
            cover = np.clip(half + 0.5 - dist, 0, 1) * style.alpha
            if style.dash:
                on, off = style.dash
                cover = np.where(((arc + t * seg_len) % (on + off)) < on,
                                 cover, 0.0)
            region = img[lo_y:hi_y + 1, lo_x:hi_x + 1]
            img[lo_y:hi_y + 1, lo_x:hi_x + 1] = \
                region * (1 - cover[..., None]) \
                + np.array(style.color) * cover[..., None]
            arc += seg_len

    def render_png(self, path, **kwargs):
        from PIL import Image
        img = self.render(**kwargs)
        Image.fromarray((img * 255 + 0.5).astype("uint8")).save(path)
        return str(path)

    def svg(self, background=(1, 1, 1)):
        bg = "#" + "".join(f"{int(c * 255):02x}"
                           for c in _color(background, "background"))
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" '
                 f'width="{self.width}" height="{self.height}" '
                 f'viewBox="0 0 {self.width} {self.height}">',
                 f'<rect width="100%" height="100%" fill="{bg}"/>']
        for s in self.strokes:
            col = "#" + "".join(f"{int(c * 255):02x}" for c in s.style.color)
            d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in s.points2d)
            dash = (f' stroke-dasharray="{s.style.dash[0]} {s.style.dash[1]}"'
                    if s.style.dash else "")
            parts.append(
                f'<path d="{d}" fill="none" stroke="{col}" '
                f'stroke-width="{s.style.thickness}" '
                f'stroke-opacity="{s.style.alpha}" stroke-linecap="round" '
                f'stroke-linejoin="round"{dash} '
                f'data-object="{s.object}" '
                f'data-types="{" ".join(sorted(s.types))}" '
                f'data-materials="{" ".join(sorted(map(str, s.materials)))}"/>')
        parts.append("</svg>")
        return "\n".join(parts)

    def save_svg(self, path, background=(1, 1, 1)):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.svg(background))
        return str(path)


# --------------------------------------------------------------------------
# the one-call API
# --------------------------------------------------------------------------
def line_art(meshes, style="ink", line_sets=None, camera=None, eye=None,
             target=(0, 0, 0.7), fov=40.0, ortho=False, ortho_scale=4.0,
             width=960, height=720, material_colors=None):
    """Meshes (IndexedMesh / dict / (verts, faces) / SceneGraph) -> LineArt.

    style: preset name (see PRESETS) unless line_sets=[LineSet(...)] given.
    Dict items may carry at=(x,y,z), color=fill, marked_edges=[(i,j),...]
    (original vertex indices), face_materials=[id per face] and
    material_colors={id: color}. material_colors here overrides per face
    for every object; IndexedMesh material-slot colours are automatic.
    """
    if int(width) < 16 or int(height) < 16:
        raise ValueError(f"width/height must be >= 16, got {width}x{height}")
    width, height = int(width), int(height)
    camera = camera or LineCamera(eye=eye or (4.5, -6.5, 3.2),
                                  target=target, fov=fov, ortho=ortho,
                                  ortho_scale=ortho_scale)
    sets = list(line_sets) if line_sets is not None else _preset_sets(style)
    if not sets:
        raise ValueError("line_sets is empty; pass at least one LineSet")
    all_edges, triangles, fill_colors, mat_colors = [], [], {}, {}
    for i, item in enumerate(_scene_items(meshes)):
        name, verts, faces, mats, marked, fill, mc, sc = _mesh_parts(item, i)
        if fill is not None:
            fill_colors[name] = fill
        else:                        # slot colours only if no object fill
            mat_colors.update({(name, k): v for k, v in sc.items()})
        # explicit per-material colours always win over the object fill;
        # keyed per object so two objects' slot 0 cannot collide
        mat_colors.update({(name, k): v for k, v in mc.items()})
        edges, tris, _info = _classify(name, verts, faces, mats, marked,
                                       camera)
        all_edges += edges
        triangles += tris
    if not all_edges:
        raise ValueError("no edges found; check the mesh has faces")
    bvh = _BVH(triangles)
    strokes, stats = [], {"edges_total": len(all_edges), "edges_selected": 0,
                          "segments_kept": 0, "segments_hidden": 0}
    for line_set in sets:
        segments = []
        for edge in all_edges:
            if line_set.objects is not None \
                    and edge.obj not in line_set.objects:
                continue
            types = set(edge.types)
            if edge.dihedral >= line_set.crease_angle:
                types.add("crease")
            else:
                types.discard("ridge")
                types.discard("valley")
            if not types.intersection(line_set.edge_types):
                continue
            stats["edges_selected"] += 1
            if line_set.visibility == "all":
                intervals = [(0.0, 1.0, True)]
            else:
                intervals = _visible_intervals(edge, camera, bvh,
                                               width, height)
            for t0, t1, visible in intervals:
                keep = visible if line_set.visibility != "hidden" \
                    else not visible
                if not keep:
                    stats["segments_hidden"] += 1
                    continue
                a3, b3 = _lerp(edge.a, edge.b, t0), _lerp(edge.a, edge.b, t1)
                pa = camera.project(a3, width, height)
                pb = camera.project(b3, width, height)
                if math.hypot(pb[0] - pa[0], pb[1] - pa[1]) < 0.4:
                    continue
                picked = types & set(line_set.edge_types)
                if picked & {"crease", "ridge", "valley"}:
                    picked |= types & {"ridge", "valley"}
                segments.append((a3, b3, pa[:2], pb[:2], frozenset(picked),
                                 edge.obj, pa[2], pb[2],
                                 frozenset(edge.materials)))
                stats["segments_kept"] += 1
        strokes += _chain(segments, line_set.style, line_set.name)
    mat_colors.update(material_colors or {})
    for key, value in mat_colors.items():    # fail early on a bad colour
        _color(value, f"material color {key!r}")
    return LineArt(strokes, camera, width, height, triangles, stats,
                   fill_colors, mat_colors)


def cheat_sheet():
    return (
        "ashen_easy wave11 Freestyle line art cheat sheet\n"
        "  line_art(meshes, style='ink'|'toon'|'blueprint'|'hidden_dashed'|\n"
        "           'silhouette'|'crease', width=960, height=720,\n"
        "           eye=(4.5,-6.5,3.2), target=(0,0,0.7), fov=40,\n"
        "           ortho=False, ortho_scale=4) -> LineArt\n"
        "  meshes: IndexedMesh | {'mesh': m, 'at': (x,y,z), 'color': c,\n"
        "          'marked_edges': [(i,j)]} | (verts, faces) | SceneGraph\n"
        f"  edge types: {', '.join(EDGE_TYPES)}\n"
        "  LineSet(name, edge_types, style, visibility='visible'|'hidden'|"
        "'all',\n          crease_angle=30, objects=None)\n"
        "  LineStyle(color='ink'|'#rrggbb', thickness=2.5, alpha=1,\n"
        "            dash=(7,5)|None, taper=(1,1), depth_scale=0..1)\n"
        "  LineArt: .strokes .counts() .render(fill=True) .render_png(p)\n"
        "           .svg() .save_svg(p); Stroke.materials = bordered mats\n"
        "  materials: face_materials=[id/face] (mesh or dict item),\n"
        "           material_colors={id: color}; slot colours automatic;\n"
        "           classify_edges(meshes, crease_angle=30) tags crease\n"
        "  limits: no suggestive contours / external-contour view map\n"
    )
