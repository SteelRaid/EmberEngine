"""ashen_easy modifier stack (wave19 A01): Blender-style non-destructive
modifiers on SceneGraph objects, evaluated for real geometry.

    g = SceneGraph()
    g.add_box("Pillar", size=(0.4, 0.4, 2.4), color="terracotta")
    g.add_modifier("Pillar", "array", count=8, offset=(1.2, 0, 0))
    g.add_modifier("Pillar", "mirror", axis="y")
    mesh = g.evaluated_mesh("Pillar")        # stack applied, base untouched
    g.apply_modifier("Pillar")               # bake first modifier for real

Every modifier is a real geometry operation on the indexed mesh (no
metadata-only stubs): mirror/array/solidify/screw/wireframe build new
topology, subdivision/boolean/remesh/weld reuse mesh_ops, deformers
(simple_deform/cast/displace/lattice/hook/shrinkwrap/smooth) move real
vertices, optionally masked by a point-attribute vertex group.
Modifiers carry show_viewport/show_render separately (Blender's eye /
camera toggles); evaluate(for_render=True) is the default everywhere.
Referenced objects (mirror_object, array object_offset, hook, boolean,
shrinkwrap target) resolve through the owning SceneGraph in world
space, so moving the reference moves the result. Honest limits:
decimate is vertex-clustering (not Blender edge-collapse), boolean /
voxel remesh are the mesh_ops SDF versions (rounded ~1 voxel), bevel
is not offered rather than faked.
"""
from __future__ import annotations

import copy
import math

from .scene_easy import EasyError
from .scene_graph import IndexedMesh, Transform, _mat_dir, _mat_point

__all__ = ["Modifier", "MODIFIER_TYPES", "apply_modifier_stack",
           "evaluate_modifier", "modifier_defaults"]

# type -> default params (also the whitelist of accepted params)
_DEFAULTS = {
    "mirror": {"axis": "x", "bisect": False, "flip": False,
               "merge_threshold": 0.001, "mirror_object": None,
               "vertex_group": None},
    "array": {"count": 3, "offset": (1.0, 0.0, 0.0),
              "relative_offset": None, "object_offset": None,
              "merge_threshold": 0.0, "vertex_group": None},
    "solidify": {"thickness": 0.05, "offset": -1.0, "material_offset": 0,
                 "rim_only": False, "vertex_group": None},
    "screw": {"axis": "z", "angle": 360.0, "steps": 16,
              "screw_offset": 0.0, "vertex_group": None},
    "wireframe": {"thickness": 0.02, "material_offset": 0, "replace": True,
                  "vertex_group": None},
    "subdivision": {"levels": 1, "render_levels": None,
                    "mode": "catmull_clark", "vertex_group": None},
    "triangulate": {"vertex_group": None},
    "weld": {"threshold": 0.001, "vertex_group": None},
    "decimate": {"ratio": 0.5, "vertex_group": None},
    "smooth": {"iterations": 2, "factor": 0.5, "vertex_group": None},
    "cast": {"shape": "sphere", "factor": 0.5, "radius": None,
             "vertex_group": None},
    "simple_deform": {"mode": "bend", "angle": 45.0, "factor": 0.5,
                      "axis": "z", "origin": None, "vertex_group": None},
    "displace": {"strength": 0.1, "midlevel": 0.5, "noise_scale": 1.5,
                 "seed": 0, "direction": "normal", "vertex_group": None},
    "lattice": {"resolution": (2, 2, 2), "offsets": None,
                "vertex_group": None},
    "hook": {"object": None, "offset": (0.0, 0.0, 0.0), "vertices": None,
             "falloff": 0.0, "vertex_group": None},
    "shrinkwrap": {"target": None, "offset": 0.0, "mode": "nearest_vertex",
                   "vertex_group": None},
    "boolean": {"object": None, "operation": "difference",
                "resolution": 40, "hide_operand": True,
                "vertex_group": None},
    "remesh": {"mode": "cleanup", "voxel_size": None, "resolution": 40,
               "vertex_group": None},
    "explode": {"factor": 0.2, "vertex_group": None},
}
MODIFIER_TYPES = tuple(_DEFAULTS)
_AXES = {"x": 0, "y": 1, "z": 2}
_MAX_VERTS = 2_000_000


def _err(code, what, where, fix):
    return EasyError(f"{what}. Fix: {fix}", code=code, what=what,
                     where=where, fix=fix)


def modifier_defaults(kind):
    if kind not in _DEFAULTS:
        raise _err("E_BAD_MODIFIER", f"unknown modifier {kind!r}",
                   "modifier", f"use one of {MODIFIER_TYPES}")
    return copy.deepcopy(_DEFAULTS[kind])


class Modifier:
    """One stack entry: type + validated params + viewport/render toggles."""

    __slots__ = ("name", "type", "params", "show_viewport", "show_render")

    def __init__(self, type, name=None, show_viewport=True,
                 show_render=True, **params):
        kind = str(type).lower().replace("-", "_").replace(" ", "_")
        kind = {"subsurf": "subdivision", "subdivide": "subdivision",
                "deform": "simple_deform"}.get(kind, kind)
        defaults = modifier_defaults(kind)
        unknown = sorted(set(params) - set(defaults))
        if unknown:
            raise _err("E_BAD_MODIFIER_PARAM",
                       f"{kind} modifier has no param(s) {unknown}",
                       "modifier",
                       f"params are {sorted(defaults)}")
        merged = {**defaults, **params}
        _validate(kind, merged)
        self.type = kind
        self.name = name or kind.replace("_", " ").title()
        self.params = merged
        self.show_viewport = bool(show_viewport)
        self.show_render = bool(show_render)

    def copy(self):
        return Modifier(self.type, name=self.name,
                        show_viewport=self.show_viewport,
                        show_render=self.show_render,
                        **copy.deepcopy(self.params))

    def to_dict(self):
        def clean(v):
            if isinstance(v, tuple):
                return [clean(x) for x in v]
            if isinstance(v, list):
                return [clean(x) for x in v]
            if isinstance(v, dict):
                return {str(k): clean(x) for k, x in v.items()}
            return v
        return {"type": self.type, "name": self.name,
                "show_viewport": self.show_viewport,
                "show_render": self.show_render,
                "params": clean(self.params)}

    @classmethod
    def from_dict(cls, d):
        return cls(d["type"], name=d.get("name"),
                   show_viewport=d.get("show_viewport", True),
                   show_render=d.get("show_render", True),
                   **(d.get("params") or {}))

    def __repr__(self):
        off = "" if self.show_render else " (render off)"
        return f"Modifier({self.name!r}, {self.type}{off})"


def _num(p, key, lo=None, hi=None):
    v = p[key]
    if not isinstance(v, (int, float)) or isinstance(v, bool) \
            or not math.isfinite(v):
        raise _err("E_BAD_MODIFIER_PARAM", f"{key} must be a number, got {v!r}",
                   key, f"pass e.g. {key}=1.0")
    if lo is not None and v < lo or hi is not None and v > hi:
        raise _err("E_BAD_MODIFIER_PARAM",
                   f"{key}={v} outside {lo}..{hi}", key,
                   "clamp it into range")
    p[key] = float(v)


def _int(p, key, lo, hi):
    v = p[key]
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
        raise _err("E_BAD_MODIFIER_PARAM",
                   f"{key} must be a whole number {lo}..{hi}, got {v!r}",
                   key, f"pass e.g. {key}={lo}")
    p[key] = int(v)


def _vec(p, key, required=False):
    v = p[key]
    if v is None:
        if required:
            raise _err("E_BAD_MODIFIER_PARAM", f"{key} is required", key,
                       f"pass {key}=(0, 0, 0)")
        return
    try:
        items = tuple(float(x) for x in v)
    except (TypeError, ValueError):
        items = ()
    if len(items) != 3 or not all(math.isfinite(x) for x in items):
        raise _err("E_BAD_MODIFIER_PARAM",
                   f"{key} must be three finite numbers, got {v!r}", key,
                   f"pass {key}=(1, 0, 0)")
    p[key] = items


def _choice(p, key, options):
    v = str(p[key]).lower()
    if v not in options:
        raise _err("E_BAD_MODIFIER_PARAM",
                   f"{key} must be one of {options}, got {p[key]!r}", key,
                   f"use {key}={options[0]!r}")
    p[key] = v


def _validate(kind, p):
    if p.get("vertex_group") is not None \
            and not isinstance(p["vertex_group"], str):
        raise _err("E_BAD_MODIFIER_PARAM", "vertex_group must be a name",
                   "vertex_group", "name a point attribute, e.g. 'weight'")
    if kind == "mirror":
        axes = p["axis"]
        if isinstance(axes, str):
            axes = tuple(axes.lower())
        axes = tuple(str(a).lower() for a in axes)
        if not axes or any(a not in _AXES for a in axes) \
                or len(set(axes)) != len(axes):
            raise _err("E_BAD_MODIFIER_PARAM",
                       f"mirror axis must be x/y/z or e.g. ('x','y'), got {p['axis']!r}",
                       "axis", "use axis='x' or axis=('x', 'y')")
        p["axis"] = axes
        _num(p, "merge_threshold", 0.0)
    elif kind == "array":
        _int(p, "count", 1, 10000)
        _vec(p, "offset", required=True)
        _vec(p, "relative_offset")
        _num(p, "merge_threshold", 0.0)
    elif kind == "solidify":
        _num(p, "thickness")
        _num(p, "offset", -1.0, 1.0)
        _int(p, "material_offset", -16, 16)
    elif kind == "screw":
        _choice(p, "axis", tuple(_AXES))
        _num(p, "angle", -1440.0, 1440.0)
        _int(p, "steps", 1, 512)
        _num(p, "screw_offset")
    elif kind == "wireframe":
        _num(p, "thickness", 0.0)
        _int(p, "material_offset", -16, 16)
    elif kind == "subdivision":
        _int(p, "levels", 0, 4)
        if p["render_levels"] is not None:
            _int(p, "render_levels", 0, 4)
        _choice(p, "mode", ("catmull_clark", "loop", "simple"))
    elif kind == "weld":
        _num(p, "threshold", 1e-9)
    elif kind == "decimate":
        _num(p, "ratio", 0.01, 1.0)
    elif kind == "smooth":
        _int(p, "iterations", 0, 200)
        _num(p, "factor", 0.0, 1.0)
    elif kind == "cast":
        _choice(p, "shape", ("sphere", "cylinder", "box"))
        _num(p, "factor", -2.0, 2.0)
        if p["radius"] is not None:
            _num(p, "radius", 1e-6)
    elif kind == "simple_deform":
        _choice(p, "mode", ("bend", "twist", "taper", "stretch"))
        _choice(p, "axis", tuple(_AXES))
        _num(p, "angle", -1440.0, 1440.0)
        _num(p, "factor", -10.0, 10.0)
        _vec(p, "origin")
    elif kind == "displace":
        _num(p, "strength")
        _num(p, "midlevel", -2.0, 2.0)
        _num(p, "noise_scale", 1e-6)
        _int(p, "seed", -10**9, 10**9)
        _choice(p, "direction", ("normal", "x", "y", "z"))
    elif kind == "lattice":
        res = p["resolution"]
        try:
            res = tuple(int(x) for x in res)
        except (TypeError, ValueError):
            res = ()
        if len(res) != 3 or any(not 2 <= r <= 16 for r in res):
            raise _err("E_BAD_MODIFIER_PARAM",
                       f"lattice resolution must be 3 ints 2..16, got {p['resolution']!r}",
                       "resolution", "use resolution=(3, 3, 3)")
        p["resolution"] = res
        if p["offsets"] is not None:
            offs = {}
            for key, val in dict(p["offsets"]).items():
                idx = tuple(int(x) for x in str(key).split(","))
                if len(idx) != 3 or any(not 0 <= idx[i] < res[i]
                                        for i in range(3)):
                    raise _err("E_BAD_MODIFIER_PARAM",
                               f"lattice offset key {key!r} outside {res}",
                               "offsets", "keys are 'i,j,k' inside resolution")
                holder = {"v": val}
                _vec(holder, "v", required=True)
                offs[",".join(str(i) for i in idx)] = holder["v"]
            p["offsets"] = offs
    elif kind == "hook":
        _vec(p, "offset", required=True)
        _num(p, "falloff", 0.0)
        if p["vertices"] is not None:
            p["vertices"] = [int(v) for v in p["vertices"]]
    elif kind == "shrinkwrap":
        _num(p, "offset")
        _choice(p, "mode", ("nearest_vertex", "project_z"))
    elif kind == "boolean":
        _choice(p, "operation", ("union", "difference", "intersect"))
        _int(p, "resolution", 8, 160)
    elif kind == "remesh":
        _choice(p, "mode", ("cleanup", "voxel"))
        if p["voxel_size"] is not None:
            _num(p, "voxel_size", 1e-6)
        _int(p, "resolution", 8, 160)
    elif kind == "explode":
        _num(p, "factor")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _weights(mesh, group):
    if not group:
        return None
    values = mesh.attributes.get("point", {}).get(group)
    if values is None:
        raise _err("E_NO_VERTEX_GROUP",
                   f"mesh {mesh.name!r} has no point attribute {group!r}",
                   "vertex_group",
                   "add one: mesh.add_attribute('point', 'weight', [...])")
    return [max(0.0, min(1.0, float(v))) for v in values]


def _rebuild(mesh, vertices, faces, face_materials=None, corner_uvs=None,
             name=None, extra_slots=0):
    """IndexedMesh from parts, keeping slots (+extra copies of slot 0)."""
    slots = [s.copy() for s in mesh.material_slots]
    while len(slots) <= extra_slots:
        slots.append(mesh.material_slots[0].copy())
    uv_layers = None
    if corner_uvs:
        uv_layers = {k: list(v) for k, v in corner_uvs.items() if v}
    return IndexedMesh(
        name or mesh.name, vertices, faces, uv_layers=uv_layers or None,
        face_materials=face_materials, material_slots=slots)


def _corner_uvs(mesh):
    out, start = {k: [] for k in mesh.uv_layers}, 0
    spans = []
    for face in mesh.faces:
        spans.append((start, len(face)))
        start += len(face)
    return spans, mesh.uv_layers


def _copy_with(mesh, vertices, name=None):
    return IndexedMesh(
        name or mesh.name, vertices, list(mesh.faces),
        uv_layers={k: list(v) for k, v in mesh.uv_layers.items()} or None,
        face_materials=list(mesh.face_materials),
        material_slots=[s.copy() for s in mesh.material_slots],
        attributes=copy.deepcopy(mesh.attributes))


def _blend(mesh, moved, group):
    w = _weights(mesh, group)
    if w is None:
        return moved
    return [tuple(a + (b - a) * w[i] for a, b in zip(v, moved[i]))
            for i, v in enumerate(mesh.vertices)]


def _vertex_normals(mesh):
    normals = [[0.0, 0.0, 0.0] for _ in mesh.vertices]
    for fi, face in enumerate(mesh.faces):
        n = mesh.face_normal(fi)
        for vi in face:
            for a in range(3):
                normals[vi][a] += n[a]
    out = []
    for n in normals:
        length = math.sqrt(sum(c * c for c in n)) or 1.0
        out.append(tuple(c / length for c in n))
    return out


def _check_cap(count, kind):
    if count > _MAX_VERTS:
        raise _err("E_MODIFIER_TOO_BIG",
                   f"{kind} would make {count:,} vertices (cap {_MAX_VERTS:,})",
                   "modifier", "lower count/steps/levels")


# --------------------------------------------------------------------------
# topology modifiers
# --------------------------------------------------------------------------
def _mirror(mesh, p, ctx):
    origin = (0.0, 0.0, 0.0)
    if p["mirror_object"]:
        origin = ctx["origin_of"](p["mirror_object"])
    verts, faces = list(mesh.vertices), list(mesh.faces)
    mats = list(mesh.face_materials)
    spans, layers = _corner_uvs(mesh)
    uvs = {k: list(v) for k, v in layers.items()}
    for axis_name in p["axis"]:
        axis = _AXES[axis_name]
        if p["bisect"]:
            # Sutherland-Hodgman clip every face against the mirror
            # half-plane (real bisect: crossing faces are cut, UVs lerp)
            sign = -1.0 if p["flip"] else 1.0
            clipped_v, clipped_f, clipped_m = [], [], []
            clipped_uv = {k: [] for k in uvs}
            start = 0
            for fi, face in enumerate(faces):
                poly = [(verts[i], {k: uvs[k][start + j] for k in uvs})
                        for j, i in enumerate(face)]
                start += len(face)
                out_poly = []
                for j in range(len(poly)):
                    cur, prv = poly[j], poly[j - 1]
                    d_cur = sign * (cur[0][axis] - origin[axis])
                    d_prv = sign * (prv[0][axis] - origin[axis])
                    def lerp(a, b, t):
                        return (tuple(a[0][q] + (b[0][q] - a[0][q]) * t
                                      for q in range(3)),
                                {k: tuple(a[1][k][q]
                                          + (b[1][k][q] - a[1][k][q]) * t
                                          for q in range(2))
                                 for k in uvs})
                    if d_cur >= -1e-9:
                        if d_prv < -1e-9:
                            out_poly.append(lerp(prv, cur,
                                                 d_prv / (d_prv - d_cur)))
                        out_poly.append(cur)
                    elif d_prv >= -1e-9:
                        out_poly.append(lerp(prv, cur,
                                             d_prv / (d_prv - d_cur)))
                if len(out_poly) >= 3:
                    base_i = len(clipped_v)
                    clipped_v.extend(q[0] for q in out_poly)
                    clipped_f.append(tuple(base_i + j
                                           for j in range(len(out_poly))))
                    clipped_m.append(mats[fi])
                    for k in uvs:
                        clipped_uv[k].extend(q[1][k] for q in out_poly)
            verts, faces, mats, uvs = clipped_v, clipped_f, clipped_m, \
                clipped_uv
            if not faces:
                raise _err("E_MODIFIER_EMPTY",
                           "mirror bisect removed every face", "bisect",
                           "flip=True keeps the other side")
        base = len(verts)
        _check_cap(base * 2, "mirror")
        mirrored = []
        for v in verts:
            m = list(v)
            m[axis] = 2 * origin[axis] - v[axis]
            mirrored.append(tuple(m))
        verts = verts + mirrored
        faces = faces + [tuple(base + i for i in reversed(f)) for f in faces]
        mats = mats + mats
        for k in uvs:
            start = 0
            extra = []
            for face in faces[:len(faces) // 2]:
                extra.extend(reversed(uvs[k][start:start + len(face)]))
                start += len(face)
            uvs[k] = uvs[k] + extra
    out = _rebuild(mesh, verts, faces, mats, uvs)
    if p["merge_threshold"] > 0:
        from .mesh_ops import weld
        try:
            out = weld(out, tolerance=p["merge_threshold"])
        except Exception:
            pass  # seam already exact / weld would empty it: keep raw
    return out


def _array(mesh, p, ctx):
    count = p["count"]
    _check_cap(len(mesh.vertices) * count, "array")
    lo, hi = mesh.bounds()
    size = tuple(hi[i] - lo[i] for i in range(3))
    rel = p["relative_offset"] or (0.0, 0.0, 0.0)
    step = tuple(p["offset"][i] + rel[i] * size[i] for i in range(3))
    matrix = ctx["matrix_of"](p["object_offset"]) if p["object_offset"] \
        else None
    verts, faces, mats = [], [], []
    spans, layers = _corner_uvs(mesh)
    uvs = {k: [] for k in layers}
    cur = None
    for i in range(count):
        base = len(verts)
        if matrix is not None:
            cur = matrix if cur is None else _mul(matrix, cur)
            placed = [_mat_point(cur, v) if i else v for v in mesh.vertices]
        else:
            placed = [tuple(v[a] + step[a] * i for a in range(3))
                      for v in mesh.vertices]
        verts.extend(placed)
        faces.extend(tuple(base + j for j in f) for f in mesh.faces)
        mats.extend(mesh.face_materials)
        for k in uvs:
            uvs[k].extend(layers[k])
    out = _rebuild(mesh, verts, faces, mats, uvs)
    if p["merge_threshold"] > 0:
        from .mesh_ops import weld
        out = weld(out, tolerance=p["merge_threshold"])
    return out


def _mul(a, b):
    return tuple(tuple(sum(a[r][k] * b[k][c] for k in range(4))
                       for c in range(4)) for r in range(4))


def _solidify(mesh, p, ctx):
    from .mesh_ops import weld
    base = weld(mesh)
    normals = _vertex_normals(base)
    t, off = p["thickness"], p["offset"]
    # offset -1: shell grows inward (original = outer), +1: outward
    outer_d = t * (off + 1) / 2
    inner_d = outer_d - t
    outer = [tuple(v[a] + normals[i][a] * outer_d for a in range(3))
             for i, v in enumerate(base.vertices)]
    inner = [tuple(v[a] + normals[i][a] * inner_d for a in range(3))
             for i, v in enumerate(base.vertices)]
    n = len(base.vertices)
    rim_slot = max(0, min(len(base.material_slots) - 1
                          + max(0, p["material_offset"]),
                          len(base.material_slots) - 1
                          + max(0, p["material_offset"])))
    faces, mats, uvs = [], [], {k: [] for k in base.uv_layers}
    spans, layers = _corner_uvs(base)
    if not p["rim_only"]:
        faces += list(base.faces)
        mats += list(base.face_materials)
        for k in uvs:
            uvs[k] += list(layers[k])
        faces += [tuple(n + i for i in reversed(f)) for f in base.faces]
        mats += list(base.face_materials)
        for k in uvs:
            start = 0
            for face in base.faces:
                uvs[k].extend(reversed(layers[k][start:start + len(face)]))
                start += len(face)
    edges = {}
    for face in base.faces:
        for k, a in enumerate(face):
            b = face[(k + 1) % len(face)]
            edges.setdefault((min(a, b), max(a, b)), []).append((a, b))
    for (a, b), uses in sorted(edges.items()):
        if len(uses) == 1:  # boundary edge -> rim quad
            x, y = uses[0]
            faces.append((y, x, n + x, n + y))
            mats.append(rim_slot)
            for k in uvs:
                uvs[k].extend([(0, 0), (1, 0), (1, 1), (0, 1)])
    return _rebuild(base, outer + inner, faces, mats, uvs,
                    extra_slots=rim_slot)


def _screw(mesh, p, ctx):
    axis = _AXES[p["axis"]]
    others = [a for a in range(3) if a != axis]
    steps = p["steps"]
    _check_cap(len(mesh.vertices) * (steps + 1), "screw")
    verts, faces, mats = [], [], []
    uvs = {k: [] for k in mesh.uv_layers}
    for s in range(steps + 1):
        ang = math.radians(p["angle"]) * s / steps
        ca, sa = math.cos(ang), math.sin(ang)
        for v in mesh.vertices:
            m = list(v)
            m[others[0]] = v[others[0]] * ca - v[others[1]] * sa
            m[others[1]] = v[others[0]] * sa + v[others[1]] * ca
            m[axis] = v[axis] + p["screw_offset"] * s / steps
            verts.append(tuple(m))
    n = len(mesh.vertices)
    for s in range(steps):
        for fi, face in enumerate(mesh.faces):
            for k in range(len(face)):
                a, b = face[k], face[(k + 1) % len(face)]
                faces.append((s * n + a, s * n + b,
                              (s + 1) * n + b, (s + 1) * n + a))
                mats.append(mesh.face_materials[fi])
                for key in uvs:
                    uvs[key].extend([(s / steps, 0), (s / steps, 1),
                                     ((s + 1) / steps, 1),
                                     ((s + 1) / steps, 0)])
    return _rebuild(mesh, verts, faces, mats, uvs)


def _wireframe(mesh, p, ctx):
    from .mesh_ops import weld
    base = weld(mesh)
    edges = {}
    for fi, face in enumerate(base.faces):
        for k, a in enumerate(face):
            b = face[(k + 1) % len(face)]
            edges.setdefault((min(a, b), max(a, b)), base.face_materials[fi])
    _check_cap(len(edges) * 8, "wireframe")
    slot = max(0, len(base.material_slots) - 1 + p["material_offset"]) \
        if p["material_offset"] else 0
    verts, faces, mats, uvs = [], [], [], {k: [] for k in base.uv_layers}
    h = p["thickness"] / 2
    for (a, b), mat in sorted(edges.items()):
        pa, pb = base.vertices[a], base.vertices[b]
        d = tuple(pb[i] - pa[i] for i in range(3))
        length = math.sqrt(sum(c * c for c in d)) or 1.0
        d = tuple(c / length for c in d)
        ref = (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0)
        u = tuple(d[(i + 1) % 3] * ref[(i + 2) % 3]
                  - d[(i + 2) % 3] * ref[(i + 1) % 3] for i in range(3))
        ul = math.sqrt(sum(c * c for c in u)) or 1.0
        u = tuple(c / ul for c in u)
        w = tuple(d[(i + 1) % 3] * u[(i + 2) % 3]
                  - d[(i + 2) % 3] * u[(i + 1) % 3] for i in range(3))
        base_i = len(verts)
        for point in (pa, pb):
            for su, sw in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
                verts.append(tuple(point[i] + (u[i] * su + w[i] * sw) * h
                                   for i in range(3)))
        for k in range(4):
            j = (k + 1) % 4
            faces.append((base_i + k, base_i + j,
                          base_i + 4 + j, base_i + 4 + k))
            mats.append(slot if p["material_offset"] else mat)
            for key in uvs:
                uvs[key].extend([(0, 0), (1, 0), (1, 1), (0, 1)])
        faces.append(tuple(base_i + k for k in (3, 2, 1, 0)))
        faces.append(tuple(base_i + 4 + k for k in range(4)))
        mats += [slot if p["material_offset"] else mat] * 2
        for key in uvs:
            uvs[key].extend([(0, 0), (1, 0), (1, 1), (0, 1)] * 2)
    if not p["replace"]:
        offset = len(verts)
        verts += list(base.vertices)
        faces += [tuple(offset + i for i in f) for f in base.faces]
        mats += list(base.face_materials)
        for k in uvs:
            uvs[k] += list(base.uv_layers[k])
    return _rebuild(base, verts, faces, mats, uvs, extra_slots=slot)


def _triangulate(mesh, p, ctx):
    faces, mats, uvs = [], [], {k: [] for k in mesh.uv_layers}
    spans, layers = _corner_uvs(mesh)
    for fi, face in enumerate(mesh.faces):
        start = spans[fi][0]
        for k in range(1, len(face) - 1):
            faces.append((face[0], face[k], face[k + 1]))
            mats.append(mesh.face_materials[fi])
            for key in uvs:
                uvs[key].extend([layers[key][start],
                                 layers[key][start + k],
                                 layers[key][start + k + 1]])
    return _rebuild(mesh, list(mesh.vertices), faces, mats, uvs)


def _decimate(mesh, p, ctx):
    """Vertex clustering: cell size grows until ~ratio of verts remain."""
    if p["ratio"] >= 1.0:
        return mesh.copy()
    lo, hi = mesh.bounds()
    diag = math.sqrt(sum((hi[i] - lo[i]) ** 2 for i in range(3))) or 1.0
    target = max(4, int(len(mesh.vertices) * p["ratio"]))
    cell = diag / 200
    for _ in range(60):
        cells = {}
        for v in mesh.vertices:
            cells.setdefault(tuple(int((v[i] - lo[i]) / cell)
                                   for i in range(3)), []).append(v)
        if len(cells) <= target:
            break
        cell *= 1.25
    keys = sorted(cells)
    index = {k: i for i, k in enumerate(keys)}
    verts = [tuple(sum(v[a] for v in cells[k]) / len(cells[k])
                   for a in range(3)) for k in keys]
    remap = [index[tuple(int((v[i] - lo[i]) / cell) for i in range(3))]
             for v in mesh.vertices]
    faces, mats = [], []
    for fi, face in enumerate(mesh.faces):
        new = []
        for i in face:
            if not new or remap[i] != new[-1]:
                new.append(remap[i])
        if len(new) > 1 and new[0] == new[-1]:
            new.pop()
        if len(set(new)) >= 3:
            faces.append(tuple(new))
            mats.append(mesh.face_materials[fi])
    if not faces:
        raise _err("E_MODIFIER_EMPTY", "decimate collapsed every face",
                   "ratio", "raise ratio toward 1")
    return _rebuild(mesh, verts, faces, mats, None)


def _explode(mesh, p, ctx):
    verts, faces, mats, uvs = [], [], [], {k: [] for k in mesh.uv_layers}
    spans, layers = _corner_uvs(mesh)
    lo, hi = mesh.bounds()
    centre = tuple((lo[i] + hi[i]) / 2 for i in range(3))
    for fi, face in enumerate(mesh.faces):
        pts = [mesh.vertices[i] for i in face]
        c = tuple(sum(q[a] for q in pts) / len(pts) for a in range(3))
        shift = tuple((c[a] - centre[a]) * p["factor"] for a in range(3))
        base = len(verts)
        verts.extend(tuple(q[a] + shift[a] for a in range(3)) for q in pts)
        faces.append(tuple(base + k for k in range(len(face))))
        mats.append(mesh.face_materials[fi])
        for k in uvs:
            uvs[k].extend(layers[k][spans[fi][0]:spans[fi][0] + len(face)])
    return _rebuild(mesh, verts, faces, mats, uvs)


# --------------------------------------------------------------------------
# deform modifiers (vertex-group blendable)
# --------------------------------------------------------------------------
def _cast(mesh, p, ctx):
    lo, hi = mesh.bounds()
    centre = tuple((lo[i] + hi[i]) / 2 for i in range(3))
    radius = p["radius"] or max(hi[i] - lo[i] for i in range(3)) / 2 or 0.5
    moved = []
    for v in mesh.vertices:
        d = tuple(v[i] - centre[i] for i in range(3))
        if p["shape"] == "sphere":
            length = math.sqrt(sum(c * c for c in d)) or 1.0
            target = tuple(centre[i] + d[i] / length * radius
                           for i in range(3))
        elif p["shape"] == "cylinder":
            length = math.hypot(d[0], d[1]) or 1.0
            target = (centre[0] + d[0] / length * radius,
                      centre[1] + d[1] / length * radius, v[2])
        else:  # box: push to the largest-axis face of the bounding cube
            m = max(abs(c) for c in d) or 1.0
            target = tuple(centre[i] + d[i] / m * radius for i in range(3))
        moved.append(tuple(v[i] + (target[i] - v[i]) * p["factor"]
                           for i in range(3)))
    return _copy_with(mesh, _blend(mesh, moved, p["vertex_group"]))


def _simple_deform(mesh, p, ctx):
    axis = _AXES[p["axis"]]
    others = [a for a in range(3) if a != axis]
    if p["mode"] == "bend" and axis != 2:
        others = [2, 1 - axis]  # bend arches up toward +Z
    lo, hi = mesh.bounds()
    origin = p["origin"] or tuple((lo[i] + hi[i]) / 2 for i in range(3))
    span = max(hi[axis] - lo[axis], 1e-9)
    moved = []
    for v in mesh.vertices:
        t = (v[axis] - lo[axis]) / span
        m = list(v)
        if p["mode"] == "twist":
            ang = math.radians(p["angle"]) * t
            ca, sa = math.cos(ang), math.sin(ang)
            x, y = v[others[0]] - origin[others[0]], \
                v[others[1]] - origin[others[1]]
            m[others[0]] = origin[others[0]] + x * ca - y * sa
            m[others[1]] = origin[others[1]] + x * sa + y * ca
        elif p["mode"] == "bend":
            ang = math.radians(p["angle"])
            if abs(ang) > 1e-9:
                radius = span / ang
                depth = v[others[0]] - origin[others[0]]
                along = v[axis] - origin[axis]
                r = radius + depth
                m[axis] = origin[axis] + r * math.sin(along / radius)
                m[others[0]] = origin[others[0]] \
                    + r * math.cos(along / radius) - radius
        elif p["mode"] == "taper":
            s = 1 + p["factor"] * (t - 0.5)
            for a in others:
                m[a] = origin[a] + (v[a] - origin[a]) * s
        else:  # stretch
            s = 1 + p["factor"] * t
            m[axis] = lo[axis] + (v[axis] - lo[axis]) * s
            shrink = 1 / math.sqrt(abs(s)) if s else 1.0
            for a in others:
                m[a] = origin[a] + (v[a] - origin[a]) * shrink
        moved.append(tuple(m))
    return _copy_with(mesh, _blend(mesh, moved, p["vertex_group"]))


def _noise(x, y, z, seed):
    """Deterministic value noise in -1..1 (trilinear hashed lattice)."""
    def hash3(i, j, k):
        n = (i * 374761393 + j * 668265263 + k * 2147483647
             + seed * 1442695041) & 0xFFFFFFFF
        n = (n ^ (n >> 13)) * 1274126177 & 0xFFFFFFFF
        return ((n ^ (n >> 16)) & 0xFFFF) / 32767.5 - 1.0
    i, j, k = math.floor(x), math.floor(y), math.floor(z)
    fx, fy, fz = x - i, y - j, z - k
    sx, sy, sz = (f * f * (3 - 2 * f) for f in (fx, fy, fz))
    def lerp(a, b, t):
        return a + (b - a) * t
    return lerp(
        lerp(lerp(hash3(i, j, k), hash3(i + 1, j, k), sx),
             lerp(hash3(i, j + 1, k), hash3(i + 1, j + 1, k), sx), sy),
        lerp(lerp(hash3(i, j, k + 1), hash3(i + 1, j, k + 1), sx),
             lerp(hash3(i, j + 1, k + 1), hash3(i + 1, j + 1, k + 1), sx),
             sy), sz)


def _displace(mesh, p, ctx):
    normals = _vertex_normals(mesh)
    moved = []
    for i, v in enumerate(mesh.vertices):
        n = _noise(v[0] * p["noise_scale"], v[1] * p["noise_scale"],
                   v[2] * p["noise_scale"], p["seed"])
        amount = (n * 0.5 + 0.5 - p["midlevel"]) * p["strength"] * 2
        if p["direction"] == "normal":
            d = normals[i]
        else:
            d = tuple(1.0 if a == _AXES[p["direction"]] else 0.0
                      for a in range(3))
        moved.append(tuple(v[a] + d[a] * amount for a in range(3)))
    return _copy_with(mesh, _blend(mesh, moved, p["vertex_group"]))


def _lattice(mesh, p, ctx):
    res = p["resolution"]
    offsets = p["offsets"] or {}
    lo, hi = mesh.bounds()
    span = tuple(max(hi[i] - lo[i], 1e-9) for i in range(3))

    def control(idx):
        return offsets.get(",".join(str(i) for i in idx), (0.0, 0.0, 0.0))

    moved = []
    for v in mesh.vertices:
        u = [max(0.0, min(1.0, (v[i] - lo[i]) / span[i])) * (res[i] - 1)
             for i in range(3)]
        base = [min(int(u[i]), res[i] - 2) for i in range(3)]
        frac = [u[i] - base[i] for i in range(3)]
        shift = [0.0, 0.0, 0.0]
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = ((frac[0] if dx else 1 - frac[0])
                         * (frac[1] if dy else 1 - frac[1])
                         * (frac[2] if dz else 1 - frac[2]))
                    off = control((base[0] + dx, base[1] + dy, base[2] + dz))
                    for a in range(3):
                        shift[a] += off[a] * w
        moved.append(tuple(v[a] + shift[a] for a in range(3)))
    return _copy_with(mesh, _blend(mesh, moved, p["vertex_group"]))


def _hook(mesh, p, ctx):
    offset = p["offset"]
    if p["object"]:
        # hook empty world position relative to this object's origin
        offset = tuple(offset[i] + ctx["origin_of"](p["object"])[i]
                       for i in range(3))
    chosen = set(p["vertices"]) if p["vertices"] is not None else None
    weights = _weights(mesh, p["vertex_group"])
    if chosen is None and weights is None:
        raise _err("E_HOOK_NO_VERTICES",
                   "hook needs vertices=[...] or a vertex_group",
                   "hook", "pass vertices=[0, 1, 2] or vertex_group='weight'")
    moved = []
    for i, v in enumerate(mesh.vertices):
        w = weights[i] if weights else (1.0 if i in chosen else 0.0)
        if chosen is not None and weights is None and p["falloff"] > 0 \
                and i not in chosen:
            dist = min(math.dist(v, mesh.vertices[j]) for j in chosen)
            w = max(0.0, 1 - dist / p["falloff"])
        moved.append(tuple(v[a] + offset[a] * w for a in range(3)))
    return _copy_with(mesh, moved)


def _shrinkwrap(mesh, p, ctx):
    if not p["target"]:
        raise _err("E_MODIFIER_NO_TARGET", "shrinkwrap needs target='Object'",
                   "target", "pass target=<object name in the scene>")
    target = ctx["mesh_of"](p["target"])  # already in this object's space
    moved = []
    for v in mesh.vertices:
        if p["mode"] == "project_z":
            best, best_d = None, None
            for q in target.vertices:
                d = (q[0] - v[0]) ** 2 + (q[1] - v[1]) ** 2
                if best_d is None or d < best_d:
                    best, best_d = q, d
            moved.append((v[0], v[1], best[2] + p["offset"]))
        else:
            best = min(target.vertices, key=lambda q: math.dist(v, q))
            d = tuple(v[i] - best[i] for i in range(3))
            length = math.sqrt(sum(c * c for c in d)) or 1.0
            moved.append(tuple(best[i] + d[i] / length * p["offset"]
                               for i in range(3)))
    return _copy_with(mesh, _blend(mesh, moved, p["vertex_group"]))


# --------------------------------------------------------------------------
# dispatch
# --------------------------------------------------------------------------
def evaluate_modifier(mesh, modifier, ctx=None, for_render=True):
    """Apply one Modifier to a mesh -> new mesh (input never mutated)."""
    ctx = ctx or _null_ctx()
    p = modifier.params
    kind = modifier.type
    if kind == "mirror":
        return _mirror(mesh, p, ctx)
    if kind == "array":
        return _array(mesh, p, ctx)
    if kind == "solidify":
        return _solidify(mesh, p, ctx)
    if kind == "screw":
        return _screw(mesh, p, ctx)
    if kind == "wireframe":
        return _wireframe(mesh, p, ctx)
    if kind == "triangulate":
        return _triangulate(mesh, p, ctx)
    if kind == "decimate":
        return _decimate(mesh, p, ctx)
    if kind == "explode":
        return _explode(mesh, p, ctx)
    if kind == "cast":
        return _cast(mesh, p, ctx)
    if kind == "simple_deform":
        return _simple_deform(mesh, p, ctx)
    if kind == "displace":
        return _displace(mesh, p, ctx)
    if kind == "lattice":
        return _lattice(mesh, p, ctx)
    if kind == "hook":
        return _hook(mesh, p, ctx)
    if kind == "shrinkwrap":
        return _shrinkwrap(mesh, p, ctx)
    if kind == "subdivision":
        levels = p["render_levels"] if (for_render
                                        and p["render_levels"] is not None) \
            else p["levels"]
        if levels == 0:
            return mesh.copy()
        from .mesh_ops import subdivide
        return subdivide(mesh, levels=levels, mode=p["mode"])
    if kind == "weld":
        from .mesh_ops import weld
        return weld(mesh, tolerance=p["threshold"])
    if kind == "smooth":
        from .mesh_ops import smooth_mesh
        if p["iterations"] == 0:
            return mesh.copy()
        out = smooth_mesh(mesh, iterations=p["iterations"],
                          factor=p["factor"])
        if p["vertex_group"]:
            # smooth welded the mesh; group weights no longer align, so
            # blend by nearest original vertex instead of faking indices
            weights = _weights(mesh, p["vertex_group"])
            verts = []
            for v in out.vertices:
                j = min(range(len(mesh.vertices)),
                        key=lambda i: math.dist(v, mesh.vertices[i]))
                w = weights[j]
                verts.append(tuple(mesh.vertices[j][a]
                                   + (v[a] - mesh.vertices[j][a]) * w
                                   for a in range(3)))
            out = _copy_with(out, verts)
        return out
    if kind == "boolean":
        if not p["object"]:
            raise _err("E_MODIFIER_NO_TARGET",
                       "boolean needs object='Cutter'", "object",
                       "pass object=<object name in the scene>")
        from .mesh_ops import boolean
        operand = ctx["mesh_of"](p["object"])
        out = boolean(mesh, operand, operation=p["operation"],
                      resolution=p["resolution"])
        # boolean keeps 2 slots (A, B); pad back to A's slot count view
        return out
    if kind == "remesh":
        from .mesh_ops import remesh
        return remesh(mesh, voxel_size=p["voxel_size"],
                      resolution=p["resolution"], mode=p["mode"])
    raise _err("E_BAD_MODIFIER", f"unknown modifier {kind!r}", "modifier",
               f"use one of {MODIFIER_TYPES}")


def _null_ctx():
    def missing(name):
        raise _err("E_MODIFIER_NO_SCENE",
                   f"modifier references object {name!r} but was evaluated "
                   "outside a SceneGraph", "object",
                   "evaluate through graph.evaluated_mesh(name)")
    return {"origin_of": missing, "matrix_of": missing, "mesh_of": missing}


def apply_modifier_stack(mesh, modifiers, ctx=None, for_render=True):
    """Run a whole stack in order; disabled entries are skipped."""
    out = mesh
    for modifier in modifiers:
        enabled = modifier.show_render if for_render \
            else modifier.show_viewport
        if enabled:
            out = evaluate_modifier(out, modifier, ctx, for_render)
    return out
