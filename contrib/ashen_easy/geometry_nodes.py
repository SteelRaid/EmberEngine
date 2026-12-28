"""Geometry Nodes, lite: a real node graph over points / mesh / instances.

Blender's workflow, minus the GUI -- built for agents.  ``scatter.py``
already had the ops (distribute, instance, attributes) but no graph;
this module is the graph: typed sockets, links, topological evaluation
with cycle detection, JSON round-trip, and a fluent builder so the
common case is five lines::

    from ashen_easy.geometry_nodes import GeometryNodes

    g = GeometryNodes("forest")
    pts   = g.scatter(count=60, size=(24, 16), seed=7, min_distance=1.4,
                      avoid=[(0, 0, 3.5)])
    pts   = g.store_attribute(pts, "scale", random=(0.7, 1.5), seed=3)
    tree  = g.join(g.cylinder(radius=0.09, height=1.1, color="brown"),
                   g.transform(g.cone(radius=0.85, height=2.6,
                                      color="green"), translate=(0, 0, 0.9)))
    trees = g.instance_on_points(pts, tree, scale_attribute="scale",
                                 rotation_z=(0, 360), seed=5)
    out   = g.join(trees, g.plane(size=(24, 16), color="sage"))
    geo   = g.evaluate(out)          # Geometry: points/mesh/instances
    print(geo.describe(), g.last_stats["order"])
    scene_graph = geo.to_scene_graph()   # instances stay shared mesh data
    realized = geo.realized()            # ...or bake into one IndexedMesh

The same graph by hand (what ``to_dict`` / ``from_dict`` round-trips)::

    g = GeometryNodes()
    g.add_node("scatter", "pts", count=40, seed=1)
    g.add_node("cube", "box", size=(0.4, 0.4, 0.4), color="gold")
    g.add_node("instance_on_points", "inst")
    g.connect("pts", "inst", "points")
    g.connect("box", "inst", "instance")
    geo = g.evaluate("inst")

A ``Geometry`` carries three domains at once, like Blender: a point
cloud (``scatter.PointCloud`` with named attributes), one merged
``scene_graph.IndexedMesh`` (material slots / UVs / attributes kept),
and unrealized instances (shared mesh + 4x4 matrix each).  Transform
applies to all three (full XYZ rotation; a mirror flips face winding
back so normals stay outward), Join merges all three, Instance on
Points consumes points into instances, Realize bakes instances into
the mesh.  Everything is seeded/deterministic and stdlib-only; the
renderer is never needed to evaluate a graph.

Wave 6 adds Boolean / Remesh / Subdivision nodes (mesh_ops.py):
``g.boolean(a, b, operation="difference", resolution=48)``,
``g.remesh(geo, voxel_size=0.08)``, ``g.subdivision(geo, levels=2)``.
They act on the realized mesh (instances bake in, points pass
through); boolean/remesh are grid-SDF ops -- watertight, accuracy
bounded by voxel size, sharp edges rounded ~1 voxel (not Blender's
exact boolean).  Subdivision is exact Catmull-Clark/Loop/Simple.

Fields + zones (Blender's field sockets / Repeat Zone / Simulation
Zone, lite)::

    g = GeometryNodes()
    pts = g.points(positions=[(0, 0, 0), (1, 0, 0), (2, 0, 0)])
    scale = g.field_math(g.field_index(), g.field_constant(value=0.5),
                         operation="add")          # 0.5, 1.5, 2.5 per point
    pts = g.store_attribute(pts, scale, name="scale")   # field socket
    # same in plain Python: (index_field() + 0.5).evaluate(geo)
    moved = g.repeat(g.cube(size=(1, 1, 1)), iterations=4,
                     body=lambda inner, cur: inner.transform(
                         cur, translate=(1, 0, 0)))   # ends at x=4
    falling = g.simulate(pts, frames=24, dt=1 / 24,
                         body=lambda inner, cur: inner.set_position(
                             cur, offset=(0, 0, -0.1)))

A ``Field`` is a lazy per-element value (position / index / named
attribute / random / zone value, combined with math) evaluated on a
domain -- points, instances, vertices or faces -- by the node that
consumes it: ``store_attribute`` (field socket), ``delete``
(selection), ``set_position`` (position/offset) and
``instance_on_points`` (scale/rotation).  Zone bodies are inner
graphs (JSON round-trips with the outer graph) or plain callables via
``RepeatZone`` / ``SimulationZone``; inside a body, ``zone_value``
reads iteration/frame/delta_time/elapsed_time and ``field_zone``
lifts one into a field.  Simulation bakes deterministically from the
initial geometry; ``SimulationZone`` also steps/seeks incrementally.

Depth wave (fields/zones/sim): domains points/instances/vertices/
faces/edges/corners with attribute interpolation between mesh domains,
normal/id/noise/switch/map-range/curve fields, random bool/vector,
field statistics, accumulate (leading/trailing/total, grouped),
sample/evaluate-at-index, sample-nearest + index-of-nearest, blur
attribute, capture/convert-domain, delete faces/vertices by selection
field, set-position on vertices, instance pick field.  Zones gain
extra state sockets (callable bodies return ``(geo, state)``; graph
bodies read state via zone_value/field_zone), nested-zone parent
values, repeat break, a Foreach Geometry Element Zone, and simulation
substeps + frame cache + ``bake_frames``.

Honest limits: fields are scalar/vector/bool only (no colour/matrix/
rotation/string fields), nearest is exact brute force O(n) per query,
edge attributes evaluate/convert but have no storage domain on
IndexedMesh (capture to corners/vertices instead), graph zone bodies
read state but only callable bodies write it, scatter is on ground
shapes (not on mesh faces -- use ``mesh_to_points`` + ``delete``).
"""
from __future__ import annotations

import copy
import difflib
import inspect
import json
import math
import random
from dataclasses import dataclass, field

from .mesh_ops import MeshOpError
from .mesh_ops import boolean as _mesh_boolean
from .mesh_ops import remesh as _mesh_remesh
from .mesh_ops import subdivide as _mesh_subdivide
from .scatter import PointCloud, ScatterError, grid_points, ring_points
from .scatter import scatter_points as _scatter_points
from .scene_graph import (
    IndexedMesh, MaterialSlot, SceneGraph, Transform, box_mesh,
    cylinder_mesh, plane_mesh, sphere_mesh,
)

__all__ = [
    "GeometryNodeError", "Geometry", "GeoInstance", "GeometryNodes",
    "NodeRef", "NODE_TYPES", "cone_mesh", "transform_geometry",
    "join_geometry", "realize_geometry", "instance_geometry",
    "forest_graph", "cheat_sheet",
    "Field", "position_field", "index_field", "attribute_field",
    "random_field", "constant_field", "zone_field", "math_field",
    "vector_field", "evaluate_field", "normal_field", "id_field",
    "noise_field", "switch_field", "captured_field",
    "DOMAIN_NAMES", "domain_size", "field_statistics",
    "accumulate_field", "evaluate_at_index", "sample_index",
    "index_of_nearest", "sample_nearest", "blur_attribute",
    "interpolate_attribute", "convert_domain_values",
    "capture_attribute",
    "RepeatZone", "SimulationZone", "ForeachZone", "repeat_zone",
    "simulation_zone", "simulate_frames", "foreach_zone",
]


class GeometryNodeError(ValueError):
    """A graph mistake with the fix written into the message."""


def _suggest(word, options):
    close = difflib.get_close_matches(str(word), list(options), n=1, cutoff=0.5)
    return f" Did you mean '{close[0]}'?" if close else ""


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v)


def _vec3(v, what, example="(0, 0, 1)"):
    if _is_num(v):
        return (float(v),) * 3
    try:
        items = tuple(float(x) for x in v)
    except (TypeError, ValueError):
        raise GeometryNodeError(
            f"{what} must be 3 numbers, got {v!r}. Example: {what}={example}."
        ) from None
    if len(items) == 2:
        items = items + (0.0,)
    if len(items) != 3 or not all(math.isfinite(x) for x in items):
        raise GeometryNodeError(
            f"{what} must be 3 finite numbers, got {v!r}. "
            f"Example: {what}={example}.")
    return items


# --------------------------------------------------------------------------
# 4x4 matrices (row-major tuples, same convention as scene_graph)
# --------------------------------------------------------------------------
_IDENTITY = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0),
             (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def _mat_mul(a, b):
    return tuple(tuple(sum(a[r][k] * b[k][c] for k in range(4))
                       for c in range(4)) for r in range(4))


def _mat_point(m, p):
    return tuple(sum(m[r][k] * p[k] for k in range(3)) + m[r][3]
                 for r in range(3))


def _mat_det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def _check_matrix(m, what="matrix"):
    try:
        rows = tuple(tuple(float(x) for x in row) for row in m)
    except (TypeError, ValueError):
        raise GeometryNodeError(
            f"{what} must be a 4x4 matrix of numbers, got {m!r}.") from None
    if len(rows) != 4 or any(len(r) != 4 for r in rows) or \
            not all(math.isfinite(x) for r in rows for x in r):
        raise GeometryNodeError(
            f"{what} must be a finite 4x4 matrix, got {m!r}.")
    return rows


def cone_mesh(name="Cone", radius=0.5, height=1.0, sides=24,
              material=None, color=None, texture=None):
    """Indexed cone, base at z=0 (scene_graph has no cone; trees need one)."""
    if not _is_num(radius) or radius <= 0 or not _is_num(height) \
            or height <= 0 or not isinstance(sides, int) or sides < 3:
        raise GeometryNodeError(
            "cone needs radius>0, height>0, sides>=3. "
            "Example: cone(radius=0.85, height=2.6, color='green').")
    ring = [(radius * math.cos(math.tau * i / sides),
             radius * math.sin(math.tau * i / sides), 0.0)
            for i in range(sides)]
    # split apex per side face so flat shading / UVs stay clean
    vertices = ring + [(0.0, 0.0, float(height))] * sides
    faces, uvs = [], []
    for i in range(sides):
        j = (i + 1) % sides
        faces.append((i, j, sides + i))
        uvs += [(i / sides, 0.0), ((i + 1) / sides, 0.0),
                ((i + 0.5) / sides, 1.0)]
    faces.append(tuple(reversed(range(sides))))            # bottom cap
    uvs += [(0.5 + x / (2 * radius), 0.5 + y / (2 * radius))
            for x, y, _ in reversed(ring)]
    return IndexedMesh(name, vertices, faces, uv_layers={"UVMap": uvs},
                       material_slots=[MaterialSlot(
                           material, color=color, texture=texture)])


# --------------------------------------------------------------------------
# Geometry: points + mesh + instances, one value (Blender's three domains)
# --------------------------------------------------------------------------
@dataclass
class GeoInstance:
    """One unrealized instance: shared mesh data + placement matrix."""
    mesh: object                       # IndexedMesh, shared, never mutated
    matrix: tuple = _IDENTITY
    attributes: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.mesh, IndexedMesh):
            raise GeometryNodeError(
                f"instance mesh must be an IndexedMesh, got {self.mesh!r}. "
                "Example: GeoInstance(box_mesh('Box')).")
        self.matrix = _check_matrix(self.matrix, "instance matrix")
        self.attributes = dict(self.attributes)

    @property
    def position(self):
        return (self.matrix[0][3], self.matrix[1][3], self.matrix[2][3])

    def transformed(self, matrix):
        return GeoInstance(self.mesh, _mat_mul(matrix, self.matrix),
                           dict(self.attributes))

    def bounds(self):
        lo, hi = self.mesh.bounds()
        corners = [_mat_point(self.matrix, (x, y, z))
                   for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                   for z in (lo[2], hi[2])]
        return (tuple(min(c[i] for c in corners) for i in range(3)),
                tuple(max(c[i] for c in corners) for i in range(3)))


def _transform_mesh(mesh, matrix, name=None):
    flip = _mat_det3(matrix) < 0
    return IndexedMesh(
        name or mesh.name,
        [_mat_point(matrix, v) for v in mesh.vertices],
        [tuple(reversed(f)) if flip else f for f in mesh.faces],
        uv_layers={k: list(v) for k, v in mesh.uv_layers.items()},
        face_materials=list(mesh.face_materials),
        material_slots=[s.copy() for s in mesh.material_slots],
        attributes=copy.deepcopy(mesh.attributes))


def _join_meshes(meshes, name="Joined"):
    """Merge IndexedMeshes: vertex offset, slot offset, UV/attr union."""
    meshes = [m for m in meshes if m is not None]
    if not meshes:
        return None
    if len(meshes) == 1:
        return meshes[0].copy()          # keep the source mesh name
    vertices, faces, face_materials, slots = [], [], [], []
    uv_names = set(meshes[0].uv_layers)
    for m in meshes[1:]:
        uv_names &= set(m.uv_layers)
    uvs = {n: [] for n in uv_names}
    domains = ("point", "face", "corner")
    attr_names = {d: [] for d in domains}
    for m in meshes:
        for d in domains:
            for n in m.attributes[d]:
                if n not in attr_names[d]:
                    attr_names[d].append(n)
    attrs = {d: {n: [] for n in attr_names[d]} for d in domains}
    slot_keys = {}
    for m in meshes:
        v_off = len(vertices)
        vertices.extend(m.vertices)
        faces.extend(tuple(i + v_off for i in f) for f in m.faces)
        remap = []
        for slot in m.material_slots:
            key = (repr(sorted(slot.material.items())), slot.link,
                   id(slot.texture))
            if key not in slot_keys:
                slot_keys[key] = len(slots)
                slots.append(slot.copy())
            remap.append(slot_keys[key])
        face_materials.extend(remap[s] for s in m.face_materials)
        for n in uv_names:
            uvs[n].extend(m.uv_layers[n])
        lengths = {"point": len(m.vertices), "face": len(m.faces),
                   "corner": m.corner_count}
        for d in domains:
            for n in attr_names[d]:
                attrs[d][n].extend(m.attributes[d].get(
                    n, [None] * lengths[d]))
    return IndexedMesh(name, vertices, faces, uv_layers=uvs or None,
                       face_materials=face_materials,
                       material_slots=slots, attributes=attrs)


class Geometry:
    """Points + mesh + instances.  Ops return new Geometry, never mutate."""

    __slots__ = ("points", "mesh", "instances")

    def __init__(self, points=None, mesh=None, instances=()):
        if points is not None and not isinstance(points, PointCloud):
            raise GeometryNodeError(
                f"points must be a scatter.PointCloud, got {points!r}.")
        if mesh is not None and not isinstance(mesh, IndexedMesh):
            raise GeometryNodeError(
                f"mesh must be a scene_graph.IndexedMesh, got {mesh!r}.")
        self.points = points
        self.mesh = mesh
        self.instances = list(instances)
        for inst in self.instances:
            if not isinstance(inst, GeoInstance):
                raise GeometryNodeError(
                    f"instances must be GeoInstance, got {inst!r}.")

    # -- counts / bounds ---------------------------------------------------
    def __len__(self):
        return len(self.points or ()) + len(self.instances) \
            + (len(self.mesh.faces) if self.mesh else 0)

    def is_empty(self):
        return not self.points and self.mesh is None and not self.instances

    def bounds(self):
        """Exact for points/mesh; conservative (AABB of the rotated
        local box) for unrealized instances -- realized().bounds()
        is exact."""
        boxes = []
        if self.points:
            boxes.append(self.points.bounds())
        if self.mesh:
            boxes.append(self.mesh.bounds())
        boxes.extend(i.bounds() for i in self.instances)
        if not boxes:
            raise GeometryNodeError(
                "bounds() of empty geometry. Fix: scatter/instance "
                "something first, or check a delete node kept anything.")
        return (tuple(min(b[0][i] for b in boxes) for i in range(3)),
                tuple(max(b[1][i] for b in boxes) for i in range(3)))

    def describe(self):
        info = {
            "points": len(self.points or ()),
            "point_attributes": sorted(self.points.attributes)
            if self.points else [],
            "mesh_vertices": len(self.mesh.vertices) if self.mesh else 0,
            "mesh_faces": len(self.mesh.faces) if self.mesh else 0,
            "mesh_triangles": len(self.mesh.triangulate())
            if self.mesh else 0,
            "material_slots": len(self.mesh.material_slots)
            if self.mesh else 0,
            "instances": len(self.instances),
            "instance_meshes": len({id(i.mesh) for i in self.instances}),
            "instance_faces": sum(len(i.mesh.faces)
                                  for i in self.instances),
        }
        if not self.is_empty():
            lo, hi = self.bounds()
            info["bounds"] = [[round(v, 4) for v in lo],
                              [round(v, 4) for v in hi]]
        return info

    def copy(self):
        return Geometry(self.points.copy() if self.points else None,
                        self.mesh.copy() if self.mesh else None,
                        [GeoInstance(i.mesh, i.matrix, dict(i.attributes))
                         for i in self.instances])

    # -- core ops (the node functions below are thin wrappers) -------------
    def transformed(self, matrix):
        matrix = _check_matrix(matrix, "transform matrix")
        points = None
        if self.points is not None:
            points = PointCloud(
                [_mat_point(matrix, p) for p in self.points.positions],
                {k: list(v) for k, v in self.points.attributes.items()},
                seed=self.points.seed)
        return Geometry(
            points,
            _transform_mesh(self.mesh, matrix) if self.mesh else None,
            [i.transformed(matrix) for i in self.instances])

    def joined(self, *others):
        geos = (self,) + others
        clouds = [g.points for g in geos if g.points is not None]
        points = None
        if clouds:
            points = clouds[0]
            for cloud in clouds[1:]:
                points = points.join(cloud)
            points = points.copy()
        return Geometry(
            points,
            _join_meshes([g.mesh for g in geos]),
            [GeoInstance(i.mesh, i.matrix, dict(i.attributes))
             for g in geos for i in g.instances])

    def realized(self, keep_points=True):
        """Bake instances into the mesh (Realize Instances)."""
        baked = [_transform_mesh(i.mesh, i.matrix) for i in self.instances]
        return Geometry(
            self.points.copy() if (keep_points and self.points) else None,
            _join_meshes([self.mesh] + baked, name="Realized"),
            [])

    def to_scene_graph(self, name="GeometryNodes", lighting="noon",
                       ground=None, realize=False):
        """-> SceneGraph.  Instances become objects sharing ONE mesh data
        per source mesh (real instancing, not copies); points are not
        renderable and are skipped.  ``realize=True`` bakes instead --
        needed only if an instance matrix contains shear."""
        graph = SceneGraph(name, lighting=lighting)
        geo = self.realized(keep_points=False) if realize else self
        if geo.mesh is not None:
            graph.add_object("Geometry", mesh=geo.mesh.copy("Geometry"))
        shared = {}
        for n, inst in enumerate(geo.instances):
            key = id(inst.mesh)
            if key not in shared:
                shared[key] = graph.add_mesh_data(
                    inst.mesh.copy(inst.mesh.name)).name
            try:
                transform = Transform.from_matrix(inst.matrix)
            except Exception as exc:
                raise GeometryNodeError(
                    f"instance {n} matrix has shear and cannot be a scene "
                    f"object transform ({exc}). Fix: "
                    "to_scene_graph(realize=True).") from None
            graph.add_object(
                f"{inst.mesh.name}.{n:03d}", mesh=shared[key],
                at=transform.location, rotate=transform.rotation,
                scale=transform.scale)
        if ground is not None:
            graph.add_plane("Ground", size=(ground, ground), color="sage",
                            at=(0, 0, -0.01))
        return graph


def transform_geometry(geo, translate=(0, 0, 0), rotation=(0, 0, 0),
                       scale=1.0, pivot=(0, 0, 0)):
    """Transform node as a function: degrees XYZ, scalar/vector scale."""
    return geo.transformed(
        Transform(translate, rotation, scale, pivot).matrix())


def join_geometry(*geos):
    if not geos:
        raise GeometryNodeError(
            "join needs at least one geometry. Example: "
            "join_geometry(trees, ground).")
    return geos[0].joined(*geos[1:])


def realize_geometry(geo, keep_points=True):
    return geo.realized(keep_points=keep_points)


def instance_geometry(points_geo, instance_geos, scale=1.0,
                      scale_attribute=None, rotation=(0, 0, 0),
                      rotation_z=None, seed=0, pick_attribute=None,
                      keep_points=False, scale_values=None,
                      rotation_values=None, pick_values=None):
    """Instance on Points: one instance per point, seeded variants.

    ``instance_geos`` is a list of Geometry (realized first if needed);
    with more than one, ``pick_attribute`` (int per point) or the seed
    chooses.  ``scale`` is a scalar, (lo, hi) random range, or (sx,sy,sz);
    ``scale_attribute`` multiplies it per point.  ``rotation_z`` is a
    fixed angle or (lo, hi) random range in degrees.  Point attributes
    ride along on each instance."""
    cloud = points_geo.points
    if cloud is None:
        raise GeometryNodeError(
            "instance_on_points: points input has no points. Fix: feed "
            "it a scatter / grid_points / mesh_to_points node.")
    if not instance_geos:
        raise GeometryNodeError(
            "instance_on_points: no instance geometry connected. Fix: "
            "connect a cube/cone/join node to the 'instance' socket.")
    meshes = []
    for geo in instance_geos:
        baked = geo.realized(keep_points=False)
        if baked.mesh is None:
            raise GeometryNodeError(
                "instance_on_points: instance geometry has no mesh "
                "(points only?). Fix: instance a cube/cone/join of meshes.")
        meshes.append(baked.mesh)
    rng = random.Random(seed)
    scales = None
    if scale_attribute is not None:
        try:
            scales = cloud.attribute(scale_attribute)
        except ScatterError as exc:
            raise GeometryNodeError(
                f"instance_on_points scale_attribute: {exc}") from None
    picks = list(pick_values) if pick_values is not None else None
    if picks is None and pick_attribute is not None:
        try:
            picks = cloud.attribute(pick_attribute)
        except ScatterError as exc:
            raise GeometryNodeError(
                f"instance_on_points pick_attribute: {exc}") from None
    instances = []
    for i, pos in enumerate(cloud.positions):
        if picks is not None:
            pick = int(picks[i]) % len(meshes)
        elif len(meshes) > 1:
            pick = rng.randrange(len(meshes))
        else:
            pick = 0
        if _is_num(scale):
            s = (float(scale),) * 3
        elif isinstance(scale, (list, tuple)) and len(scale) == 2 \
                and all(_is_num(v) for v in scale):
            s = (rng.uniform(scale[0], scale[1]),) * 3
        else:
            s = _vec3(scale, "instance scale", "(1, 1, 2)")
        if min(s) <= 0:
            raise GeometryNodeError(
                f"instance scale must be > 0, got {scale!r}. "
                "Example: scale=1.2 or scale=(0.8, 1.4).")
        if scales is not None:
            factor = scales[i]
            if not _is_num(factor) or factor <= 0:
                raise GeometryNodeError(
                    f"scale attribute '{scale_attribute}' value {factor!r} "
                    f"at point {i} is not a positive number. Fix: store "
                    "positive scales, e.g. random=(0.7, 1.5).")
            s = tuple(v * factor for v in s)
        if scale_values is not None:      # scale field, per point
            factor = scale_values[i]
            if _is_num(factor):
                factor = (float(factor),) * 3
            else:
                factor = _vec3(factor, "scale field value", "(1, 1, 2)")
            if min(factor) <= 0:
                raise GeometryNodeError(
                    f"scale field value {scale_values[i]!r} at point {i} "
                    "is not positive. Fix: clamp the field, e.g. "
                    "field.clamp(0.1, 3).")
            s = tuple(v * factor[k] for k, v in enumerate(s))
        rot = list(_vec3(rotation, "instance rotation", "(0, 0, 45)"))
        if rotation_values is not None:   # rotation field, degrees XYZ
            extra = _vec3(rotation_values[i], "rotation field value",
                          "(0, 0, 45)")
            rot = [rot[k] + extra[k] for k in range(3)]
        if rotation_z is not None:
            if _is_num(rotation_z):
                rot[2] += float(rotation_z)
            elif isinstance(rotation_z, (list, tuple)) \
                    and len(rotation_z) == 2:
                rot[2] += rng.uniform(rotation_z[0], rotation_z[1])
            else:
                raise GeometryNodeError(
                    f"rotation_z must be degrees or (lo, hi), got "
                    f"{rotation_z!r}. Example: rotation_z=(0, 360).")
        attrs = {k: v[i] for k, v in cloud.attributes.items()}
        attrs["instance_index"] = pick
        instances.append(GeoInstance(
            meshes[pick],
            Transform(pos, tuple(rot), s).matrix(), attrs))
    # the base mesh/instances of the points input pass through (Blender
    # keeps the rest of the geometry); the points themselves are consumed
    return Geometry(cloud.copy() if keep_points else None,
                    points_geo.mesh.copy() if points_geo.mesh else None,
                    [GeoInstance(i.mesh, i.matrix, dict(i.attributes))
                     for i in points_geo.instances] + instances)


# --------------------------------------------------------------------------
# Fields: lazy per-element values (Blender field sockets, lite)
# --------------------------------------------------------------------------
_FIELD_OPS = {"constant", "position", "index", "attribute", "random",
              "zone", "math", "vector", "component", "normal", "id",
              "noise", "switch", "map_range", "curve", "values"}
_MATH_BINARY = {"add", "subtract", "multiply", "divide", "power",
                "modulo", "min", "max", "dot", "cross",
                "greater", "less", "greater_equal", "less_equal",
                "equal", "not_equal", "and", "or", "atan2", "log",
                "snap", "pingpong", "smooth_min", "smooth_max",
                "rotate", "reflect", "project", "distance"}
_MATH_UNARY = {"negate", "abs", "sqrt", "floor", "ceil", "sin", "cos",
               "length", "normalize", "not", "clamp", "tan", "asin",
               "acos", "atan", "exp", "inverse_sqrt", "sign", "round",
               "trunc", "fraction", "radians", "degrees", "wrap"}
MATH_OPERATIONS = sorted(_MATH_BINARY | _MATH_UNARY)


def _is_vec(v):
    return isinstance(v, (list, tuple)) and len(v) == 3 and \
        all(_is_num(x) for x in v)


def _field_value(v, what="field value"):
    if isinstance(v, bool) or _is_num(v):
        return v
    if _is_vec(v):
        return tuple(float(x) for x in v)
    raise GeometryNodeError(
        f"{what} must be a number, bool or (x, y, z), got {v!r}. "
        "Example: constant_field(0.5) or constant_field((0, 0, 1)).")


def _spec_of(value):
    """Field | scalar | vector -> JSON-friendly spec dict."""
    if isinstance(value, Field):
        return copy.deepcopy(value.spec)
    v = _field_value(value, "field operand")
    return {"op": "constant",
            "value": list(v) if isinstance(v, tuple) else v}


class Field:
    """One lazy per-element value; combine with + - * / and methods,
    evaluate on a geometry domain.  The spec is a plain dict, so a
    field graph JSON round-trips like any other node graph."""

    __slots__ = ("spec",)

    def __init__(self, spec):
        if not isinstance(spec, dict) or spec.get("op") not in _FIELD_OPS:
            raise GeometryNodeError(
                f"bad field spec {spec!r}. Fix: build fields with "
                "position_field() / index_field() / attribute_field() / "
                "random_field() / constant_field(), then combine them.")
        self.spec = copy.deepcopy(spec)

    # -- constructors ------------------------------------------------------
    @classmethod
    def position(cls):
        return cls({"op": "position"})

    @classmethod
    def index(cls):
        return cls({"op": "index"})

    @classmethod
    def attribute(cls, name, default=None):
        spec = {"op": "attribute", "name": str(name)}
        if default is not None:
            v = _field_value(default, "attribute default")
            spec["default"] = list(v) if isinstance(v, tuple) else v
        return cls(spec)

    @classmethod
    def random(cls, seed=0, min=0.0, max=1.0, kind="float",
               probability=0.5):
        if kind not in ("float", "bool", "vector", "int"):
            raise GeometryNodeError(
                f"random kind must be float/bool/vector/int, got "
                f"{kind!r}.")
        if not _is_num(min) or not _is_num(max) or max < min:
            raise GeometryNodeError(
                f"random field needs min <= max numbers, got "
                f"min={min!r} max={max!r}. Example: random_field(seed=3, "
                "min=0.7, max=1.5).")
        if not _is_num(probability) or not 0.0 <= probability <= 1.0:
            raise GeometryNodeError(
                f"random probability must be 0..1, got {probability!r}.")
        return cls({"op": "random", "seed": int(seed), "kind": kind,
                    "min": float(min), "max": float(max),
                    "probability": float(probability)})

    @classmethod
    def normal(cls):
        return cls({"op": "normal"})

    @classmethod
    def id(cls):
        return cls({"op": "id"})

    @classmethod
    def noise(cls, seed=0, scale=1.0, octaves=4, detail=None):
        if not _is_num(scale) or scale <= 0:
            raise GeometryNodeError(
                f"noise scale must be > 0, got {scale!r}.")
        octaves = int(detail if detail is not None else octaves)
        if not 1 <= octaves <= 8:
            raise GeometryNodeError(
                f"noise octaves must be 1..8, got {octaves!r}.")
        return cls({"op": "noise", "seed": int(seed),
                    "scale": float(scale), "octaves": octaves})

    @classmethod
    def constant(cls, value):
        return cls(_spec_of(value))

    @classmethod
    def zone(cls, name, default=None):
        spec = {"op": "zone", "name": str(name)}
        if default is not None:
            v = _field_value(default, "zone default")
            spec["default"] = list(v) if isinstance(v, tuple) else v
        return cls(spec)

    # -- combining ---------------------------------------------------------
    def _math(self, operation, other=None, **params):
        spec = {"op": "math", "operation": operation,
                "a": copy.deepcopy(self.spec)}
        if other is not None:
            spec["b"] = _spec_of(other)
        spec.update(params)
        return Field(spec)

    def __add__(self, other):
        return self._math("add", other)

    __radd__ = __add__

    def __sub__(self, other):
        return self._math("subtract", other)

    def __rsub__(self, other):
        return Field(_spec_of(other))._math("subtract", self)

    def __mul__(self, other):
        return self._math("multiply", other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._math("divide", other)

    def __rtruediv__(self, other):
        return Field(_spec_of(other))._math("divide", self)

    def __pow__(self, other):
        return self._math("power", other)

    def __mod__(self, other):
        return self._math("modulo", other)

    def __neg__(self):
        return self._math("negate")

    def __gt__(self, other):
        return self._math("greater", other)

    def __lt__(self, other):
        return self._math("less", other)

    def __ge__(self, other):
        return self._math("greater_equal", other)

    def __le__(self, other):
        return self._math("less_equal", other)

    def clamp(self, lo, hi):
        if not _is_num(lo) or not _is_num(hi) or hi < lo:
            raise GeometryNodeError(
                f"clamp needs lo <= hi numbers, got {lo!r}, {hi!r}.")
        return self._math("clamp", lo=float(lo), hi=float(hi))

    def length(self):
        return self._math("length")

    def normalized(self):
        return self._math("normalize")

    def dot(self, other):
        return self._math("dot", other)

    def cross(self, other):
        return self._math("cross", other)

    def component(self, axis):
        axis = {"x": 0, "y": 1, "z": 2}.get(str(axis).lower(), axis)
        if axis not in (0, 1, 2):
            raise GeometryNodeError(
                f"component axis must be 'x', 'y' or 'z', got {axis!r}.")
        return Field({"op": "component", "axis": axis,
                      "a": copy.deepcopy(self.spec)})

    def map_range(self, from_min=0.0, from_max=1.0, to_min=0.0,
                  to_max=1.0, clamp=True, smooth=False):
        """Blender Map Range: linear (or smoothstep) remap."""
        if from_max == from_min:
            raise GeometryNodeError(
                "map_range from_min must differ from from_max.")
        return Field({"op": "map_range", "a": copy.deepcopy(self.spec),
                      "from_min": float(from_min),
                      "from_max": float(from_max),
                      "to_min": float(to_min), "to_max": float(to_max),
                      "clamp": bool(clamp), "smooth": bool(smooth)})

    def curve(self, points):
        """Float Curve: piecewise-linear through [(x, y), ...]."""
        pts = sorted((float(x), float(y)) for x, y in points)
        if len(pts) < 2:
            raise GeometryNodeError(
                "curve needs at least 2 points, e.g. [(0, 0), (1, 1)].")
        return Field({"op": "curve", "a": copy.deepcopy(self.spec),
                      "points": [list(p) for p in pts]})

    def switch(self, true_value, false_value):
        """This (bool) field picks per element: switch_field()."""
        return switch_field(self, true_value, false_value)

    def rotate(self, axis=(0, 0, 1), degrees=0.0):
        """Rotate a vector field around ``axis``; degrees may be a
        field (per-element angle)."""
        return self._math("rotate", degrees,
                          axis=list(_vec3(axis, "rotate axis")))

    def reflect(self, normal):
        return self._math("reflect", normal)

    def project(self, other):
        return self._math("project", other)

    def distance(self, other):
        return self._math("distance", other)

    def to_dict(self):
        return copy.deepcopy(self.spec)

    @classmethod
    def from_dict(cls, spec):
        return cls(spec)

    def __repr__(self):
        return f"Field({self.spec.get('op')})"

    # -- evaluation --------------------------------------------------------
    def evaluate(self, geometry, domain="points", zone=None):
        """-> list of values, one per element of ``domain``
        (points | instances | vertices | faces)."""
        return evaluate_field(self, geometry, domain=domain, zone=zone)


def position_field():
    return Field.position()


def index_field():
    return Field.index()


def attribute_field(name, default=None):
    return Field.attribute(name, default=default)


def random_field(seed=0, min=0.0, max=1.0, kind="float",
                 probability=0.5):
    """Random Value field: kind float/int/bool/vector, seeded by
    element index (stable across evaluations, Blender-style ID seed
    when combined with id_field via math)."""
    return Field.random(seed=seed, min=min, max=max, kind=kind,
                        probability=probability)


def normal_field():
    """Normal field: face/corner/vertex normals on mesh domains,
    instance up rotated by its matrix, point 'normal' attribute or
    +Z, edge direction (tangent) on the edges domain."""
    return Field.normal()


def id_field():
    """ID field: 'id' attribute when present, else element index."""
    return Field.id()


def noise_field(seed=0, scale=1.0, octaves=4):
    """Noise Texture field: smooth value-noise fBm at the element
    position, 0..1, deterministic for a seed."""
    return Field.noise(seed=seed, scale=scale, octaves=octaves)


def switch_field(condition, true_value, false_value):
    """Switch field: per-element pick by a bool condition field."""
    return Field({"op": "switch", "condition": _spec_of(condition),
                  "true": _spec_of(true_value),
                  "false": _spec_of(false_value)})


def captured_field(values):
    """A field holding already-computed per-element values (what
    accumulate/statistics capture produces); index out of range is
    an error, never a silent wrap."""
    vals = [_field_value(v, "captured value") for v in values]
    return Field({"op": "values",
                  "values": [list(v) if isinstance(v, tuple) else v
                             for v in vals]})


def constant_field(value):
    return Field.constant(value)


def zone_field(name, default=None):
    return Field.zone(name, default=default)


def math_field(operation, a, b=None, **params):
    if operation not in _MATH_BINARY | _MATH_UNARY:
        raise GeometryNodeError(
            f"unknown field math operation '{operation}'."
            f"{_suggest(operation, MATH_OPERATIONS)} "
            f"Valid: {', '.join(MATH_OPERATIONS)}.")
    if operation in _MATH_BINARY and b is None:
        raise GeometryNodeError(
            f"field math '{operation}' needs two fields. Example: "
            f"math_field('{operation}', index_field(), 0.5).")
    return Field(_spec_of(a))._math(operation, b, **params)


def vector_field(x=0.0, y=0.0, z=0.0):
    """Combine three scalar fields/numbers into one vector field."""
    return Field({"op": "vector", "x": _spec_of(x), "y": _spec_of(y),
                  "z": _spec_of(z)})


DOMAIN_NAMES = ("points", "instances", "vertices", "faces", "edges",
                "corners")
_DOMAIN_ALIASES = {"point": None, "vertex": "vertices",
                   "face": "faces", "edge": "edges",
                   "corner": "corners", "face_corner": "corners",
                   "instance": "instances"}


def _canonical_domain(geometry, domain):
    domain = str(domain).lower()
    if domain == "point":            # Blender point domain is ambiguous
        return "points" if geometry.points is not None else "vertices"
    domain = _DOMAIN_ALIASES.get(domain, domain)
    if domain not in DOMAIN_NAMES:
        raise GeometryNodeError(
            f"field domain must be one of {DOMAIN_NAMES}, got "
            f"{domain!r}.")
    return domain


def _mesh_edges(mesh):
    """Unique undirected edges, sorted -- the edges domain order."""
    edges = set()
    for face in mesh.faces:
        for k, a in enumerate(face):
            b = face[(k + 1) % len(face)]
            edges.add((min(a, b), max(a, b)))
    return sorted(edges)


def _corner_map(mesh):
    """-> [(face_index, vertex_index), ...] in corner order."""
    return [(fi, vi) for fi, face in enumerate(mesh.faces) for vi in face]


def _avg_values(values):
    """Mean of numbers / vectors / bools (bool mean is a fraction)."""
    values = list(values)
    if _is_vec(values[0]):
        return tuple(sum(v[k] for v in values) / len(values)
                     for k in range(3))
    return sum(float(v) for v in values) / len(values)


def _mesh_domain_attrs(mesh, domain):
    """Attributes on a mesh domain, interpolating from the other
    domains when a name is not native (Blender domain conversion):
    native wins, then point->face/corner/edge averages, face->vertex/
    corner/edge averages, corner->vertex/face averages."""
    point, face, corner = (mesh.attributes[d]
                           for d in ("point", "face", "corner"))
    names = set(point) | set(face) | set(corner)
    corners = _corner_map(mesh)
    edges = _mesh_edges(mesh)
    out = {}
    for name in names:
        if domain == "vertices":
            if name in point:
                out[name] = list(point[name])
            elif name in face:
                out[name] = [_avg_values(
                    face[name][fi] for fi, f in enumerate(mesh.faces)
                    if vi in f) if any(vi in f for f in mesh.faces)
                    else 0.0 for vi in range(len(mesh.vertices))]
            else:
                out[name] = [_avg_values(
                    corner[name][ci] for ci, (_fi, v) in
                    enumerate(corners) if v == vi)
                    if any(v == vi for _fi, v in corners) else 0.0
                    for vi in range(len(mesh.vertices))]
        elif domain == "faces":
            if name in face:
                out[name] = list(face[name])
            elif name in point:
                out[name] = [_avg_values(point[name][vi] for vi in f)
                             for f in mesh.faces]
            else:
                pos, vals = 0, []
                for f in mesh.faces:
                    vals.append(_avg_values(
                        corner[name][pos:pos + len(f)]))
                    pos += len(f)
                out[name] = vals
        elif domain == "corners":
            if name in corner:
                out[name] = list(corner[name])
            elif name in point:
                out[name] = [point[name][vi] for _fi, vi in corners]
            else:
                out[name] = [face[name][fi] for fi, _vi in corners]
        elif domain == "edges":
            if name in point:
                out[name] = [_avg_values((point[name][a],
                                          point[name][b]))
                             for a, b in edges]
            elif name in face:
                out[name] = []
                for a, b in edges:
                    adj = [face[name][fi]
                           for fi, f in enumerate(mesh.faces)
                           if a in f and b in f]
                    out[name].append(_avg_values(adj) if adj else 0.0)
            else:
                out[name] = [_avg_values(
                    corner[name][ci] for ci, (fi, vi) in
                    enumerate(corners) if vi in (a, b))
                    for a, b in edges]
    return out


def _unit(v, fallback=(0.0, 0.0, 1.0)):
    n = math.dist((0, 0, 0), v)
    return tuple(x / n for x in v) if n else fallback


def _domain_elements(geometry, domain):
    """-> (positions, attributes-dict, normals) for one domain."""
    if not isinstance(geometry, Geometry):
        raise GeometryNodeError(
            f"field evaluate needs a Geometry, got {geometry!r}.")
    domain = _canonical_domain(geometry, domain)
    if domain == "points":
        if geometry.points is None:
            raise GeometryNodeError(
                "field domain 'points': geometry has no points. Fix: "
                "evaluate on the scatter output, or domain='instances'.")
        attrs = geometry.points.attributes
        normals = [tuple(v) if _is_vec(v) else (0.0, 0.0, 1.0)
                   for v in attrs.get("normal",
                                      [(0, 0, 1)] * len(geometry.points))]
        return list(geometry.points.positions), attrs, normals
    if domain == "instances":
        if not geometry.instances:
            raise GeometryNodeError(
                "field domain 'instances': no instances. Fix: instance "
                "first, or domain='points'.")
        names = set()
        for inst in geometry.instances:
            names.update(inst.attributes)
        attrs = {k: [inst.attributes.get(k) for inst in geometry.instances]
                 for k in names}
        normals = []
        for inst in geometry.instances:
            m = inst.matrix
            normals.append(_unit((m[0][2], m[1][2], m[2][2])))
        return [i.position for i in geometry.instances], attrs, normals
    if geometry.mesh is None:
        raise GeometryNodeError(
            f"field domain '{domain}': geometry has no mesh. Fix: "
            "feed a cube/join of meshes, or domain='points'.")
    mesh = geometry.mesh
    attrs = _mesh_domain_attrs(mesh, domain)
    if domain == "vertices":
        normals = []
        for vi in range(len(mesh.vertices)):
            adj = [mesh.face_normal(fi) for fi, f in enumerate(mesh.faces)
                   if vi in f]
            normals.append(_unit(tuple(sum(n[k] for n in adj)
                                       for k in range(3)))
                           if adj else (0.0, 0.0, 1.0))
        return list(mesh.vertices), attrs, normals
    if domain == "faces":
        centers = [tuple(sum(mesh.vertices[i][k] for i in face)
                         / len(face) for k in range(3))
                   for face in mesh.faces]
        return centers, attrs, [mesh.face_normal(fi)
                                for fi in range(len(mesh.faces))]
    if domain == "corners":
        corners = _corner_map(mesh)
        return ([mesh.vertices[vi] for _fi, vi in corners], attrs,
                [mesh.face_normal(fi) for fi, _vi in corners])
    edges = _mesh_edges(mesh)                    # edges: midpoint+tangent
    positions = [tuple((mesh.vertices[a][k] + mesh.vertices[b][k]) / 2
                       for k in range(3)) for a, b in edges]
    normals = [_unit(tuple(mesh.vertices[b][k] - mesh.vertices[a][k]
                           for k in range(3)), (1.0, 0.0, 0.0))
               for a, b in edges]
    return positions, attrs, normals


def domain_size(geometry, domain="points"):
    """Domain Size node: element count of one domain (0 when the
    geometry has none of it, unlike field evaluation)."""
    if not isinstance(geometry, Geometry):
        raise GeometryNodeError(
            f"domain_size needs a Geometry, got {geometry!r}.")
    domain = _canonical_domain(geometry, domain)
    if domain == "points":
        return len(geometry.points or ())
    if domain == "instances":
        return len(geometry.instances)
    if geometry.mesh is None:
        return 0
    return {"vertices": len(geometry.mesh.vertices),
            "faces": len(geometry.mesh.faces),
            "edges": len(_mesh_edges(geometry.mesh)),
            "corners": geometry.mesh.corner_count}[domain]



def _hash01(ix, iy, iz, seed):
    h = (ix * 374761393 + iy * 668265263 + iz * 1274126177
         + seed * 974634211) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFF) / 0x1000000


def _noise_value(position, seed, scale, octaves):
    """Value-noise fBm, 0..1: trilinear smoothstep lattice."""
    total, amp, norm = 0.0, 1.0, 0.0
    freq = scale
    for octave in range(octaves):
        p = [position[k] * freq for k in range(3)]
        base = [math.floor(v) for v in p]
        frac = [v - b for v, b in zip(p, base)]
        smooth = [t * t * (3 - 2 * t) for t in frac]
        value = 0.0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = ((smooth[0] if dx else 1 - smooth[0])
                         * (smooth[1] if dy else 1 - smooth[1])
                         * (smooth[2] if dz else 1 - smooth[2]))
                    value += w * _hash01(base[0] + dx, base[1] + dy,
                                         base[2] + dz,
                                         seed + octave * 101)
        total += amp * value
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / norm


def _eval_spec(spec, index, position, attributes, zone, depth=0,
               normal=(0.0, 0.0, 1.0)):
    if depth > 64:
        raise GeometryNodeError("field is nested too deep (>64 levels).")
    op = spec.get("op")

    def sub(s):
        return _eval_spec(s, index, position, attributes, zone,
                          depth + 1, normal)

    if op == "constant":
        v = spec["value"]
        return tuple(v) if isinstance(v, list) else v
    if op == "position":
        return tuple(position)
    if op == "normal":
        return tuple(normal)
    if op == "index":
        return index
    if op == "id":
        ids = attributes.get("id")
        return ids[index] if ids is not None and ids[index] is not None \
            else index
    if op == "values":
        values = spec["values"]
        if index >= len(values):
            raise GeometryNodeError(
                f"captured field has {len(values)} values, element "
                f"{index} asked. Fix: capture on the same domain/size "
                "you evaluate on.")
        v = values[index]
        return tuple(v) if isinstance(v, list) else v
    if op == "attribute":
        name = spec["name"]
        value = attributes[name][index] if name in attributes else None
        if value is None:
            if "default" in spec:
                v = spec["default"]
                return tuple(v) if isinstance(v, list) else v
            raise GeometryNodeError(
                f"field attribute '{name}' not found. Available: "
                f"{sorted(attributes)}. Fix: store_attribute it first, "
                "or attribute_field(name, default=0).")
        return value
    if op == "random":
        rng = random.Random(int(spec["seed"]) * 1000003 + index)
        kind = spec.get("kind", "float")
        if kind == "bool":
            return rng.random() < spec.get("probability", 0.5)
        if kind == "vector":
            return tuple(rng.uniform(spec["min"], spec["max"])
                         for _ in range(3))
        if kind == "int":
            return rng.randint(int(spec["min"]), int(spec["max"]))
        return rng.uniform(spec["min"], spec["max"])
    if op == "noise":
        return _noise_value(position, int(spec.get("seed", 0)),
                            float(spec.get("scale", 1.0)),
                            int(spec.get("octaves", 4)))
    if op == "zone":
        name = spec["name"]
        if zone and name in zone:
            return zone[name]
        if "default" in spec:
            v = spec["default"]
            return tuple(v) if isinstance(v, list) else v
        raise GeometryNodeError(
            f"zone field '{name}' has no value here. Fix: use it inside "
            "a repeat/simulation/foreach zone body (iteration / frame / "
            "delta_time / elapsed_time / state names), or give a default.")
    if op == "switch":
        return sub(spec["true"]) if sub(spec["condition"]) \
            else sub(spec["false"])
    if op == "map_range":
        v = sub(spec["a"])
        if _is_vec(v):
            raise GeometryNodeError(
                "map_range needs a scalar field; map a .component() "
                "or .length() instead.")
        t = (float(v) - spec["from_min"]) / \
            (spec["from_max"] - spec["from_min"])
        if spec.get("clamp", True):
            t = min(max(t, 0.0), 1.0)
        if spec.get("smooth"):
            t = t * t * (3 - 2 * t)
        return spec["to_min"] + t * (spec["to_max"] - spec["to_min"])
    if op == "curve":
        v = float(sub(spec["a"]))
        pts = spec["points"]
        if v <= pts[0][0]:
            return pts[0][1]
        if v >= pts[-1][0]:
            return pts[-1][1]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x0 <= v <= x1:
                return y0 if x1 == x0 else \
                    y0 + (y1 - y0) * (v - x0) / (x1 - x0)
    if op == "vector":
        return tuple(float(sub(spec[k])) for k in ("x", "y", "z"))
    if op == "component":
        v = sub(spec["a"])
        if not _is_vec(v):
            raise GeometryNodeError(
                f"component needs a vector field, got {v!r} at element "
                f"{index}. Fix: position_field().component('z').")
        return float(v[spec["axis"]])
    if op == "math":
        a = sub(spec["a"])
        b = sub(spec["b"]) if "b" in spec else None
        return _field_math(spec["operation"], a, b, spec)
    raise GeometryNodeError(f"unknown field op {op!r}.")


def _broadcast(a, b, fn):
    if _is_vec(a) and _is_vec(b):
        return tuple(fn(x, y) for x, y in zip(a, b))
    if _is_vec(a):
        return tuple(fn(x, b) for x in a)
    if _is_vec(b):
        return tuple(fn(a, y) for y in b)
    return fn(a, b)


def _field_math(operation, a, b, spec):
    if operation in ("dot", "cross", "reflect", "project", "distance",
                      "rotate"):
        if operation == "rotate":
            if not _is_vec(a):
                raise GeometryNodeError("rotate needs a vector field.")
            axis = _unit(tuple(spec.get("axis", (0, 0, 1))))
            ang = math.radians(float(b or 0.0))
            cos_a, sin_a = math.cos(ang), math.sin(ang)
            cross = (axis[1] * a[2] - axis[2] * a[1],
                     axis[2] * a[0] - axis[0] * a[2],
                     axis[0] * a[1] - axis[1] * a[0])
            dot = sum(axis[k] * a[k] for k in range(3))
            return tuple(a[k] * cos_a + cross[k] * sin_a
                         + axis[k] * dot * (1 - cos_a) for k in range(3))
        if not (_is_vec(a) and _is_vec(b)):
            raise GeometryNodeError(
                f"{operation} needs two vector fields.")
        if operation == "dot":
            return sum(x * y for x, y in zip(a, b))
        if operation == "cross":
            return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0])
        if operation == "distance":
            return math.dist(a, b)
        denom = sum(x * x for x in b)
        if operation == "project":
            if not denom:
                return (0.0, 0.0, 0.0)
            s = sum(x * y for x, y in zip(a, b)) / denom
            return tuple(s * y for y in b)
        n = _unit(b)                                # reflect
        d = 2.0 * sum(x * y for x, y in zip(a, n))
        return tuple(a[k] - d * n[k] for k in range(3))
    scalar = {"add": lambda x, y: x + y, "subtract": lambda x, y: x - y,
              "multiply": lambda x, y: x * y,
              "divide": lambda x, y: x / y if y else 0.0,
              "power": lambda x, y: x ** y,
              "modulo": lambda x, y: x % y if y else 0.0,
              "min": min, "max": max,
              "atan2": math.atan2,
              "log": lambda x, y: math.log(x, y) if x > 0 and y > 0
              and y != 1 else 0.0,
              "snap": lambda x, y: round(x / y) * y if y else x,
              "pingpong": lambda x, y: (abs((x % (2 * y)) - y)
                                        if y else 0.0)}
    if operation in scalar:
        return _broadcast(a, b, scalar[operation])
    if operation in ("smooth_min", "smooth_max"):
        dist = float(spec.get("distance", 0.5)) or 1e-6

        def smooth(x, y):
            h = min(max(0.5 + 0.5 * (y - x) / dist, 0.0), 1.0)
            if operation == "smooth_max":
                h = 1.0 - h
            return y * (1 - h) + x * h - dist * h * (1 - h) \
                if operation == "smooth_min" else \
                y * (1 - h) + x * h + dist * h * (1 - h)
        return _broadcast(a, b, smooth)
    if operation in ("greater", "less", "greater_equal", "less_equal",
                     "equal", "not_equal"):
        if _is_vec(a) or _is_vec(b):
            raise GeometryNodeError(
                f"field compare '{operation}' needs scalar fields; "
                "compare .length() or .component('z') instead.")
        eps = float(spec.get("epsilon", 0.0))
        return {"greater": a > b, "less": a < b,
                "greater_equal": a >= b, "less_equal": a <= b,
                "equal": abs(a - b) <= eps,
                "not_equal": abs(a - b) > eps}[operation]
    if operation in ("and", "or"):
        return bool(a and b) if operation == "and" else bool(a or b)
    if operation == "not":
        return not a
    if operation == "length":
        return math.dist((0, 0, 0), a) if _is_vec(a) else abs(a)
    if operation == "normalize":
        if not _is_vec(a):
            raise GeometryNodeError("normalize needs a vector field.")
        return _unit(a, (0.0, 0.0, 0.0))
    if operation == "clamp":
        lo, hi = spec.get("lo", 0.0), spec.get("hi", 1.0)
        fn = lambda x: min(max(x, lo), hi)  # noqa: E731
        return tuple(fn(x) for x in a) if _is_vec(a) else fn(a)
    if operation == "wrap":
        lo, hi = float(spec.get("lo", 0.0)), float(spec.get("hi", 1.0))
        span = hi - lo
        fn = lambda x: lo + ((x - lo) % span) if span else lo  # noqa
        return tuple(fn(x) for x in a) if _is_vec(a) else fn(a)
    unary = {"negate": lambda x: -x, "abs": abs,
             "sqrt": lambda x: math.sqrt(x) if x > 0 else 0.0,
             "inverse_sqrt": lambda x: 1.0 / math.sqrt(x) if x > 0
             else 0.0,
             "floor": lambda x: float(math.floor(x)),
             "ceil": lambda x: float(math.ceil(x)),
             "round": lambda x: float(round(x)),
             "trunc": lambda x: float(math.trunc(x)),
             "fraction": lambda x: x - math.floor(x),
             "sign": lambda x: (x > 0) - (x < 0),
             "exp": math.exp, "sin": math.sin, "cos": math.cos,
             "tan": math.tan,
             "asin": lambda x: math.asin(min(max(x, -1), 1)),
             "acos": lambda x: math.acos(min(max(x, -1), 1)),
             "atan": math.atan, "radians": math.radians,
             "degrees": math.degrees}
    if operation in unary:
        fn = unary[operation]
        return tuple(fn(x) for x in a) if _is_vec(a) else fn(a)
    raise GeometryNodeError(
        f"unknown field math operation '{operation}'."
        f"{_suggest(operation, MATH_OPERATIONS)}")


def evaluate_field(field, geometry, domain="points", zone=None):
    """Evaluate a Field (or spec dict) on one geometry domain -> list.
    Domains: points/instances/vertices/faces/edges/corners."""
    if isinstance(field, dict):
        field = Field(field)
    if not isinstance(field, Field):
        raise GeometryNodeError(
            f"evaluate_field needs a Field, got {field!r}. Example: "
            "evaluate_field(index_field() * 0.5, geo).")
    positions, attributes, normals = _domain_elements(geometry, domain)
    return [_eval_spec(field.spec, i, pos, attributes, zone,
                       normal=normals[i])
            for i, pos in enumerate(positions)]


def _field_values(field_or_values, geometry, domain, zone=None):
    """Field | list | attribute-name -> per-element values list."""
    if isinstance(field_or_values, str):
        field_or_values = attribute_field(field_or_values)
    if isinstance(field_or_values, (Field, dict)):
        return evaluate_field(field_or_values, geometry, domain=domain,
                              zone=zone)
    values = list(field_or_values)
    size = domain_size(geometry, domain)
    if len(values) != size:
        raise GeometryNodeError(
            f"values has {len(values)} entries, domain '{domain}' has "
            f"{size} elements.")
    return values


def field_statistics(field_or_values, geometry, domain="points",
                     selection=None, zone=None):
    """Field Min/Max + statistics: count/sum/mean/min/max/range/
    median/variance/stddev (+ min_index/max_index for scalars).
    Vector fields give componentwise tuples.  ``selection`` is a
    bool field/list restricting the elements counted."""
    values = _field_values(field_or_values, geometry, domain, zone)
    if selection is not None:
        keep = _field_values(selection, geometry, domain, zone)
        values = [v for v, k in zip(values, keep) if k]
    if not values:
        raise GeometryNodeError(
            "field_statistics: no elements selected. Fix: widen the "
            "selection or check the domain has elements.")
    if _is_vec(values[0]):
        stats = {"count": len(values)}
        for key in ("sum", "mean", "min", "max", "median", "variance",
                    "stddev"):
            stats[key] = tuple(
                _scalar_stats([float(v[k]) for v in values])[key]
                for k in range(3))
        stats["range"] = tuple(stats["max"][k] - stats["min"][k]
                               for k in range(3))
        return stats
    return _scalar_stats([float(v) for v in values])


def _scalar_stats(nums):
    n = len(nums)
    mean = sum(nums) / n
    ordered = sorted(nums)
    median = ordered[n // 2] if n % 2 else \
        (ordered[n // 2 - 1] + ordered[n // 2]) / 2
    variance = sum((v - mean) ** 2 for v in nums) / n
    return {"count": n, "sum": sum(nums), "mean": mean,
            "min": min(nums), "max": max(nums),
            "range": max(nums) - min(nums), "median": median,
            "variance": variance, "stddev": math.sqrt(variance),
            "min_index": nums.index(min(nums)),
            "max_index": nums.index(max(nums))}


def accumulate_field(field_or_values, geometry, domain="points",
                     group=None, output="leading", zone=None):
    """Accumulate Field node: running sum in element order.
    output='leading' (sum before this element), 'trailing' (sum
    including it), 'total' (group total repeated), or 'all' for a
    dict of the three lists.  ``group`` (field/list/attribute name)
    restarts the accumulation per group id, Blender-style."""
    if output not in ("leading", "trailing", "total", "all"):
        raise GeometryNodeError(
            f"accumulate output must be leading/trailing/total/all, "
            f"got {output!r}.")
    values = _field_values(field_or_values, geometry, domain, zone)
    groups = [0] * len(values) if group is None else \
        _field_values(group, geometry, domain, zone)
    zero = (0.0, 0.0, 0.0) if values and _is_vec(values[0]) else 0.0

    def add(a, b):
        return tuple(a[k] + float(b[k]) for k in range(3)) \
            if _is_vec(b) else a + float(b)

    totals = {}
    for v, g in zip(values, groups):
        totals[g] = add(totals.get(g, zero), v)
    leading, trailing, running = [], [], {}
    for v, g in zip(values, groups):
        before = running.get(g, zero)
        leading.append(before)
        running[g] = add(before, v)
        trailing.append(running[g])
    result = {"leading": leading, "trailing": trailing,
              "total": [totals[g] for g in groups]}
    return result if output == "all" else result[output]


def sample_index(field_or_values, geometry, index, domain="points",
                 mode="clamp", zone=None):
    """Sample Index / Evaluate at Index: value(s) at element
    ``index`` (int, list of ints, or an index field evaluated on
    ``domain``).  mode='clamp'|'wrap'|'error' for out-of-range."""
    values = _field_values(field_or_values, geometry, domain, zone)
    if not values:
        raise GeometryNodeError(
            f"sample_index: domain '{domain}' is empty.")
    if isinstance(index, (Field, dict)):
        index = evaluate_field(index, geometry, domain=domain, zone=zone)
    single = isinstance(index, (int, float)) and \
        not isinstance(index, bool)
    indices = [index] if single else list(index)
    out = []
    for i in indices:
        i = int(i)
        if mode == "clamp":
            i = min(max(i, 0), len(values) - 1)
        elif mode == "wrap":
            i %= len(values)
        elif mode == "error" and not 0 <= i < len(values):
            raise GeometryNodeError(
                f"sample_index {i} outside 0..{len(values) - 1}.")
        elif mode not in ("clamp", "wrap", "error"):
            raise GeometryNodeError(
                f"sample_index mode must be clamp/wrap/error, got "
                f"{mode!r}.")
        out.append(values[i])
    return out[0] if single else out


# Blender name for the same node
evaluate_at_index = sample_index


def index_of_nearest(geometry, position, domain="points"):
    """Index of Nearest: (index, distance) of the closest element
    centre to ``position`` -- or a list of those for a list of
    positions.  Exact brute force."""
    positions, _attrs, _n = _domain_elements(geometry, domain)
    if not positions:
        raise GeometryNodeError(
            f"index_of_nearest: domain '{domain}' is empty.")
    single = _is_vec(position)
    queries = [position] if single else list(position)
    out = []
    for q in queries:
        q = _vec3(q, "nearest position")
        best = min(range(len(positions)),
                   key=lambda i: math.dist(positions[i], q))
        out.append((best, math.dist(positions[best], q)))
    return out[0] if single else out


def sample_nearest(field_or_values, geometry, position,
                   domain="points", zone=None):
    """Sample Nearest: field value at the element closest to
    ``position`` (or per position in a list)."""
    values = _field_values(field_or_values, geometry, domain, zone)
    found = index_of_nearest(geometry, position, domain=domain)
    if isinstance(found, tuple):
        return values[found[0]]
    return [values[i] for i, _d in found]


def _adjacency(geometry, domain, neighbors, radius):
    size = domain_size(geometry, domain)
    if domain == "vertices" and geometry.mesh is not None:
        adj = [set() for _ in range(size)]
        for a, b in _mesh_edges(geometry.mesh):
            adj[a].add(b)
            adj[b].add(a)
        return [sorted(s) for s in adj]
    if domain == "faces" and geometry.mesh is not None:
        adj = [set() for _ in range(size)]
        edge_faces = {}
        for fi, face in enumerate(geometry.mesh.faces):
            for k, a in enumerate(face):
                edge = tuple(sorted((a, face[(k + 1) % len(face)])))
                edge_faces.setdefault(edge, []).append(fi)
        for faces in edge_faces.values():
            for fi in faces:
                adj[fi].update(f for f in faces if f != fi)
        return [sorted(s) for s in adj]
    positions, _a, _n = _domain_elements(geometry, domain)
    adj = []
    for i, pos in enumerate(positions):
        ranked = sorted((math.dist(pos, positions[j]), j)
                        for j in range(size) if j != i)
        if radius is not None:
            adj.append([j for d, j in ranked if d <= radius])
        else:
            adj.append([j for _d, j in ranked[:neighbors]])
    return adj


def blur_attribute(geometry, field_or_values, name=None,
                   domain="points", iterations=1, weight=0.5,
                   neighbors=4, radius=None, zone=None):
    """Blur Attribute node: neighbour-average smoothing.  Mesh
    vertices/faces blur over topology; points/instances over the
    ``neighbors`` nearest (or all within ``radius``).  Returns the
    blurred values, or a new Geometry with them stored as ``name``
    when name is given."""
    if not _is_num(weight) or not 0.0 <= weight <= 1.0:
        raise GeometryNodeError(
            f"blur weight must be 0..1, got {weight!r}.")
    iterations = _zone_count(iterations, "iterations")
    values = _field_values(field_or_values, geometry, domain, zone)
    adj = _adjacency(geometry, domain, neighbors, radius)
    for _ in range(iterations):
        values = [
            _avg_values([values[i]] * 0 + [values[i]]) if not adj[i]
            else _blend(values[i],
                        _avg_values(values[j] for j in adj[i]), weight)
            for i in range(len(values))]
    if name is None:
        return values
    return capture_attribute(geometry, values, name, domain=domain)


def _blend(a, b, weight):
    if _is_vec(a):
        return tuple(a[k] * (1 - weight) + b[k] * weight
                     for k in range(3))
    return float(a) * (1 - weight) + float(b) * weight


def convert_domain_values(geometry, values, from_domain, to_domain):
    """Interpolate per-element values between mesh domains (equal-
    weight averages over the topology mapping; bool becomes a
    fraction).  points<->instances is identity when counts match."""
    from_domain = _canonical_domain(geometry, from_domain)
    to_domain = _canonical_domain(geometry, to_domain)
    values = list(values)
    if len(values) != domain_size(geometry, from_domain):
        raise GeometryNodeError(
            f"convert: {len(values)} values for domain "
            f"'{from_domain}' with "
            f"{domain_size(geometry, from_domain)} elements.")
    if from_domain == to_domain:
        return values
    if {from_domain, to_domain} == {"points", "instances"}:
        if len(values) != domain_size(geometry, to_domain):
            raise GeometryNodeError(
                "convert points<->instances needs equal counts "
                f"({len(values)} vs "
                f"{domain_size(geometry, to_domain)}).")
        return values
    if geometry.mesh is None:
        raise GeometryNodeError(
            f"convert {from_domain}->{to_domain} needs a mesh.")
    mesh = geometry.mesh
    corners, edges = _corner_map(mesh), _mesh_edges(mesh)
    mapping = None
    key = (from_domain, to_domain)
    if key == ("vertices", "faces"):
        mapping = [list(f) for f in mesh.faces]
    elif key == ("faces", "vertices"):
        mapping = [[fi for fi, f in enumerate(mesh.faces) if vi in f]
                   for vi in range(len(mesh.vertices))]
    elif key == ("vertices", "corners"):
        mapping = [[vi] for _fi, vi in corners]
    elif key == ("faces", "corners"):
        mapping = [[fi] for fi, _vi in corners]
    elif key == ("corners", "vertices"):
        mapping = [[ci for ci, (_fi, v) in enumerate(corners)
                    if v == vi] for vi in range(len(mesh.vertices))]
    elif key == ("corners", "faces"):
        mapping = []
        pos = 0
        for f in mesh.faces:
            mapping.append(list(range(pos, pos + len(f))))
            pos += len(f)
    elif key == ("vertices", "edges"):
        mapping = [[a, b] for a, b in edges]
    elif key == ("faces", "edges"):
        mapping = [[fi for fi, f in enumerate(mesh.faces)
                    if a in f and b in f] for a, b in edges]
    elif key == ("edges", "vertices"):
        mapping = [[ei for ei, (a, b) in enumerate(edges)
                    if vi in (a, b)]
                   for vi in range(len(mesh.vertices))]
    elif key == ("edges", "faces"):
        edge_index = {e: i for i, e in enumerate(edges)}
        mapping = [[edge_index[tuple(sorted(
            (f[k], f[(k + 1) % len(f)])))] for k in range(len(f))]
            for f in mesh.faces]
    elif key == ("corners", "edges"):
        mapping = [[ci for ci, (_fi, vi) in enumerate(corners)
                    if vi in (a, b)] for a, b in edges]
    elif key == ("edges", "corners"):
        mapping = [[ei for ei, (a, b) in enumerate(edges) if vi in (a, b)]
                   for _fi, vi in corners]
    if mapping is None:
        raise GeometryNodeError(
            f"convert {from_domain}->{to_domain} is not supported. "
            "Supported: between vertices/faces/edges/corners, and "
            "points<->instances with equal counts.")
    return [_avg_values(values[i] for i in src) if src else 0.0
            for src in mapping]


def interpolate_attribute(geometry, field_or_values, from_domain,
                          to_domain, name=None, zone=None):
    """Evaluate on ``from_domain``, interpolate to ``to_domain``;
    returns values, or a Geometry storing them as ``name``."""
    values = _field_values(field_or_values, geometry, from_domain, zone)
    converted = convert_domain_values(geometry, values, from_domain,
                                      to_domain)
    if name is None:
        return converted
    return capture_attribute(geometry, converted, name, domain=to_domain)


def capture_attribute(geometry, field_or_values, name,
                      domain="points", zone=None):
    """Capture Attribute / Store Named Attribute as a function:
    evaluate the field on ``domain`` and store it under ``name``.
    Returns a new Geometry; the input is not mutated."""
    if not name:
        raise GeometryNodeError(
            "capture_attribute needs name='scale'.")
    domain = _canonical_domain(geometry, domain)
    values = _field_values(field_or_values, geometry, domain, zone)
    out = geometry.copy()
    if domain == "points":
        if out.points is None:
            raise GeometryNodeError(
                "capture on points: geometry has no points.")
        out.points = out.points.with_attribute(name, values)
    elif domain == "instances":
        for inst, value in zip(out.instances, values):
            inst.attributes[name] = value
    elif domain in ("vertices", "faces", "corners"):
        if out.mesh is None:
            raise GeometryNodeError(
                f"capture on {domain}: geometry has no mesh.")
        mesh_domain = {"vertices": "point", "faces": "face",
                       "corners": "corner"}[domain]
        out.mesh.add_attribute(mesh_domain, name, list(values))
    else:
        raise GeometryNodeError(
            "capture on edges: IndexedMesh has no edge attribute "
            "storage. Fix: interpolate_attribute(..., to_domain="
            "'corners'/'vertices', name=...) instead.")
    return out



# --------------------------------------------------------------------------
# Zones: Repeat + Simulation + Foreach Element (graph bodies/callables)
# Extra state sockets: state={...} in, callable body may return
# (geometry, {name: new_value}) to write state; graph bodies read
# state via zone_value/field_zone.  Nested zones see parent values.
# --------------------------------------------------------------------------
_ZONE_MAX = 10000


def _zone_count(value, what):
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int) or isinstance(value, bool) \
            or not 0 <= value <= _ZONE_MAX:
        raise GeometryNodeError(
            f"{what} must be a whole number 0..{_ZONE_MAX}, got "
            f"{value!r}. Example: {what}=24.")
    return value


def _body_graph(body, node):
    """Inner graph dict / GeometryNodes / NodeRef -> GeometryNodes."""
    if isinstance(body, NodeRef):
        graph = body.graph
        data = graph.to_dict()
        data["output"] = body.id
        return GeometryNodes.from_dict(data)
    if isinstance(body, GeometryNodes):
        return GeometryNodes.from_dict(body.to_dict())
    if isinstance(body, dict):
        return GeometryNodes.from_dict(copy.deepcopy(body))
    raise GeometryNodeError(
        f"{node} body must be an inner graph (GeometryNodes / its "
        f"to_dict() / an output NodeRef), got {body!r}. Fix: "
        "g.repeat(geo, iterations=4, body=lambda inner, cur: ...) "
        "builds one for you.")


def _run_body(body, geometry, zone, label):
    """One zone step -> (Geometry, state-update dict or None).
    Graph body or callable(geo, zone-dict); a callable may return
    ``(geometry, {state_name: value})`` to write zone state, and
    ``{"break": True}`` in a repeat/foreach stops the zone early."""
    if isinstance(body, (dict, GeometryNodes, NodeRef)):
        graph = body if isinstance(body, GeometryNodes) \
            else _body_graph(body, label)
        result = graph.evaluate(inputs={"geometry": geometry},
                                _zone=dict(zone))
    elif callable(body):
        try:
            arity = len([p for p in
                         inspect.signature(body).parameters.values()
                         if p.kind in (p.POSITIONAL_ONLY,
                                       p.POSITIONAL_OR_KEYWORD)])
        except (TypeError, ValueError):
            arity = 2
        if arity >= 3:
            result = body(geometry, zone.get("frame",
                                             zone.get("iteration", 0)),
                          zone.get("delta_time", 1.0))
        elif arity == 2:
            result = body(geometry, dict(zone))
        else:
            result = body(geometry)
    else:
        raise GeometryNodeError(
            f"{label} body must be a callable or inner graph, got "
            f"{body!r}.")
    update = None
    if isinstance(result, tuple) and len(result) == 2 \
            and isinstance(result[1], dict):
        result, update = result
    if not isinstance(result, Geometry):
        raise GeometryNodeError(
            f"{label} body must return a Geometry (or (Geometry, "
            f"state-dict)), got {result!r} at {zone}. Fix: return the "
            "transformed/joined geometry.")
    return result, update


def _zone_dict(parent, state, own):
    zone = dict(parent or {})
    zone.update(copy.deepcopy(state or {}))
    zone.update(own)
    zone["state"] = copy.deepcopy(state or {})
    return zone


class RepeatZone:
    """Repeat Zone: feed the output back in, ``iterations`` times.
    Body: callable(geo, zone) with zone['iteration'], or inner graph.
    ``state={...}`` adds state sockets (callable writes them back,
    ``{"break": True}`` stops early); ``.state`` holds the final."""

    def __init__(self, iterations, body, state=None):
        self.iterations = _zone_count(iterations, "iterations")
        self.body = body
        self.initial_state = copy.deepcopy(state or {})
        self.state = copy.deepcopy(self.initial_state)
        self.history = []
        self.iterations_run = 0

    def run(self, geometry, track=False, _parent=None):
        geo = _geo(geometry, "repeat_zone", "geometry").copy()
        self.history = []
        self.state = copy.deepcopy(self.initial_state)
        self.iterations_run = 0
        for i in range(self.iterations):
            geo, update = _run_body(
                self.body, geo,
                _zone_dict(_parent, self.state,
                           {"iteration": i, "index": i,
                            "iterations": self.iterations}),
                "repeat_zone")
            self.iterations_run = i + 1
            if update:
                stop = bool(update.pop("break", False))
                self.state.update(update)
                if track:
                    self.history.append(geo.describe())
                if stop:
                    break
            elif track:
                self.history.append(geo.describe())
        return geo

    __call__ = run


def repeat_zone(geometry, iterations, body, track=False, state=None,
                return_state=False):
    """Repeat ``body`` on ``geometry``; iterations=0 returns a copy.
    With state=/return_state, returns (geometry, final_state)."""
    zone = RepeatZone(iterations, body, state=state)
    geo = zone.run(geometry, track=track)
    return (geo, zone.state) if return_state else geo


class SimulationZone:
    """Simulation Zone: state carried frame to frame (attributes are
    the state, like Blender, plus optional ``state={...}`` sockets).
    ``step()`` advances incrementally, ``seek(frame)`` replays from
    the initial geometry (or the nearest cached frame) when going
    backwards, ``bake(frames)`` is the deterministic whole run and
    ``bake_frames(frames)`` returns every frame.  ``substeps`` splits
    each frame's dt (zone delta_time is the substep dt, substep
    index in zone['substep']).  Body: callable(geo, zone) with
    frame/delta_time/elapsed_time, or an inner graph reading
    zone_value / field_zone."""

    def __init__(self, initial, body, dt=1.0 / 24.0, start_frame=0,
                 state=None, substeps=1, cache=False):
        if not _is_num(dt) or dt <= 0:
            raise GeometryNodeError(
                f"simulation dt must be > 0 seconds, got {dt!r}. "
                "Example: dt=1/24.")
        substeps = _zone_count(substeps, "substeps")
        if substeps < 1:
            raise GeometryNodeError(
                f"simulation substeps must be >= 1, got {substeps!r}.")
        self.initial = _geo(initial, "simulation_zone",
                            "geometry").copy()
        self.body, self.dt = body, float(dt)
        self.start_frame = int(start_frame)
        self.substeps = substeps
        self.cache_enabled = bool(cache)
        self.initial_state = copy.deepcopy(state or {})
        self._cache = {}
        self.reset()

    def reset(self):
        self.geometry = self.initial.copy()
        self.frame = self.start_frame
        self.step_count = 0
        self.state = copy.deepcopy(self.initial_state)
        self._cache = {}
        if self.cache_enabled:
            self._store_cache()
        return self.geometry

    @property
    def elapsed(self):
        return self.step_count * self.dt

    def _store_cache(self):
        self._cache[self.frame] = (self.geometry.copy(),
                                   copy.deepcopy(self.state),
                                   self.step_count)

    def step(self, frames=1, _parent=None):
        frames = _zone_count(frames, "frames")
        sub_dt = self.dt / self.substeps
        for _ in range(frames):
            self.step_count += 1
            self.frame = self.start_frame + self.step_count
            for sub in range(self.substeps):
                self.geometry, update = _run_body(
                    self.body, self.geometry,
                    _zone_dict(_parent, self.state, {
                        "frame": self.frame, "step": self.step_count,
                        "delta_time": sub_dt, "frame_dt": self.dt,
                        "substep": sub, "substeps": self.substeps,
                        "elapsed_time": (self.step_count - 1) * self.dt
                        + (sub + 1) * sub_dt}),
                    "simulation_zone")
                if update:
                    update.pop("break", None)
                    self.state.update(update)
            if self.cache_enabled:
                self._store_cache()
        return self.geometry

    def seek(self, frame):
        frame = int(frame)
        if frame < self.start_frame:
            raise GeometryNodeError(
                f"seek frame {frame} is before start_frame "
                f"{self.start_frame}.")
        if frame < self.frame:
            cached = [f for f in self._cache if f <= frame]
            if cached:
                nearest = max(cached)
                geo, state, steps = self._cache[nearest]
                self.geometry = geo.copy()
                self.state = copy.deepcopy(state)
                self.step_count = steps
                self.frame = nearest
            else:
                self.reset()
        return self.step(frame - self.frame)

    def bake(self, frames):
        """Deterministic run from initial; leaves this zone at the end."""
        self.reset()
        return self.step(frames)

    def bake_frames(self, frames, include_initial=True):
        """Bake and return [initial?, frame1, ..., frameN] copies --
        the frame cache a renderer/timeline consumes."""
        self.reset()
        out = [self.geometry.copy()] if include_initial else []
        for _ in range(_zone_count(frames, "frames")):
            out.append(self.step(1).copy())
        return out


def simulation_zone(initial, body, frames, dt=1.0 / 24.0,
                    start_frame=0, state=None, substeps=1,
                    return_state=False):
    """Bake a simulation: initial geometry stepped ``frames`` times."""
    zone = SimulationZone(initial, body, dt=dt, start_frame=start_frame,
                          state=state, substeps=substeps)
    geo = zone.bake(frames)
    return (geo, zone.state) if return_state else geo


def simulate_frames(initial, body, frames, dt=1.0 / 24.0,
                    start_frame=0, state=None, substeps=1,
                    include_initial=True):
    """Bake a simulation to a list of per-frame geometries."""
    return SimulationZone(initial, body, dt=dt,
                          start_frame=start_frame, state=state,
                          substeps=substeps).bake_frames(
                              frames, include_initial=include_initial)


def _element_geometry(geometry, domain, index):
    """One element as its own Geometry (foreach zone input)."""
    if domain == "points":
        cloud = geometry.points
        return Geometry(points=PointCloud(
            [cloud.positions[index]],
            {k: [v[index]] for k, v in cloud.attributes.items()},
            seed=cloud.seed))
    if domain == "instances":
        inst = geometry.instances[index]
        return Geometry(instances=[GeoInstance(inst.mesh, inst.matrix,
                                               dict(inst.attributes))])
    mesh = geometry.mesh
    if domain == "vertices":
        return Geometry(points=PointCloud(
            [mesh.vertices[index]],
            {k: [v[index]] for k, v in
             mesh.attributes["point"].items()}))
    if domain == "faces":
        face = mesh.faces[index]
        remap = {vi: n for n, vi in enumerate(face)}
        attrs = {"point": {k: [v[vi] for vi in face] for k, v in
                           mesh.attributes["point"].items()},
                 "face": {k: [v[index]] for k, v in
                          mesh.attributes["face"].items()}}
        return Geometry(mesh=IndexedMesh(
            f"{mesh.name}.face{index}",
            [mesh.vertices[vi] for vi in face],
            [tuple(remap[vi] for vi in face)],
            face_materials=[mesh.face_materials[index]],
            material_slots=[s.copy() for s in mesh.material_slots],
            attributes=attrs))
    raise GeometryNodeError(
        f"foreach domain must be points/instances/vertices/faces, "
        f"got {domain!r}. Edges/corners have no standalone geometry; "
        "foreach over faces or vertices instead.")


class ForeachZone:
    """Foreach Geometry Element Zone (Blender 4.3+): run ``body``
    once per element of ``domain``; the body receives that single
    element as geometry (one point / instance / vertex-point / face
    mesh) plus zone index/count/element attributes, and all body
    outputs are joined.  ``selection`` (bool field/list) skips
    elements; ``state`` carries an accumulator across elements."""

    def __init__(self, body, domain="points", selection=None,
                 state=None):
        self.body = body
        self.domain = domain
        self.selection = selection
        self.initial_state = copy.deepcopy(state or {})
        self.state = copy.deepcopy(self.initial_state)
        self.elements_run = 0

    def run(self, geometry, _parent=None):
        geo = _geo(geometry, "foreach_zone", "geometry")
        domain = _canonical_domain(geo, self.domain)
        size = domain_size(geo, domain)
        if size == 0:
            raise GeometryNodeError(
                f"foreach_zone: domain '{domain}' has no elements. "
                "Fix: foreach over a domain the geometry has.")
        positions, attrs, normals = _domain_elements(geo, domain)
        keep = [True] * size if self.selection is None else \
            [bool(v) for v in _field_values(self.selection, geo, domain)]
        self.state = copy.deepcopy(self.initial_state)
        self.elements_run = 0
        outputs = []
        for i in range(size):
            if not keep[i]:
                continue
            element_attrs = {k: v[i] for k, v in attrs.items()
                             if v[i] is not None}
            out, update = _run_body(
                self.body, _element_geometry(geo, domain, i),
                _zone_dict(_parent, self.state, {
                    "index": i, "element_index": i, "count": size,
                    "domain": domain, "position": positions[i],
                    "normal": normals[i],
                    "attributes": element_attrs}),
                "foreach_zone")
            outputs.append(out)
            self.elements_run += 1
            if update:
                stop = bool(update.pop("break", False))
                self.state.update(update)
                if stop:
                    break
        if not outputs:
            return Geometry()
        return join_geometry(*outputs)

    __call__ = run


def foreach_zone(geometry, body, domain="points", selection=None,
                 state=None, return_state=False):
    """Foreach element zone as a function (see ForeachZone)."""
    zone = ForeachZone(body, domain=domain, selection=selection,
                       state=state)
    geo = zone.run(geometry)
    return (geo, zone.state) if return_state else geo



# --------------------------------------------------------------------------
# Node definitions: socket types are "geometry" | "value" | "vector"
# --------------------------------------------------------------------------
def _geo(value, node, socket):
    if not isinstance(value, Geometry):
        raise GeometryNodeError(
            f"node '{node}' socket '{socket}' needs geometry, got "
            f"{value!r}.")
    return value


def _n_group_input(ctx, inputs, p):
    name = p.get("name", "geometry")
    if name not in ctx["inputs"]:
        raise GeometryNodeError(
            f"group_input '{name}' was not supplied. Fix: "
            f"evaluate(out, inputs={{{name!r}: geometry}}).")
    value = ctx["inputs"][name]
    if not isinstance(value, Geometry):
        raise GeometryNodeError(
            f"group_input '{name}' must be a Geometry, got {value!r}.")
    return value


def _primitive(mesh):
    return lambda ctx, inputs, p: Geometry(mesh=mesh)


def _n_scatter(ctx, inputs, p):
    cloud = _scatter_points(
        p.get("count"), density=p.get("density"),
        size=tuple(p.get("size", (20.0, 20.0))),
        shape=p.get("shape", "rect"), center=tuple(p.get("center", (0, 0, 0))),
        seed=p.get("seed", 0), min_distance=p.get("min_distance", 0.0),
        avoid=[tuple(a) for a in p.get("avoid", ())],
        height=p.get("height", 0.0),
        radius=p.get("radius"), inner_radius=p.get("inner_radius", 0.0),
        on_shortfall=p.get("on_shortfall", "error"))
    return Geometry(points=cloud)


def _n_points(ctx, inputs, p):
    positions = p.get("positions") or []
    attrs = p.get("attributes") or {}
    return Geometry(points=PointCloud(
        [tuple(pos) for pos in positions],
        {k: list(v) for k, v in attrs.items()}))


def _n_transform(ctx, inputs, p):
    scale = inputs.get("scale", p.get("scale", 1.0))
    translate = inputs.get("translate", p.get("translate", (0, 0, 0)))
    return transform_geometry(
        _geo(inputs["geometry"], "transform", "geometry"),
        translate=_vec3(translate, "translate"),
        rotation=_vec3(p.get("rotation", (0, 0, 0)), "rotation"),
        scale=scale, pivot=_vec3(p.get("pivot", (0, 0, 0)), "pivot"))


def _field_input(ctx, inputs, socket, geometry, domain="points"):
    field = inputs.get(socket)
    if field is None:
        return None
    if not isinstance(field, Field):
        raise GeometryNodeError(
            f"socket '{socket}' needs a field, got {field!r}. Fix: "
            "connect a field_position/field_index/field_math node.")
    return field.evaluate(geometry, domain=domain, zone=ctx.get("zone"))


def _n_instance(ctx, inputs, p):
    points = _geo(inputs["points"], "instance_on_points", "points")
    return instance_geometry(
        points,
        [_geo(g, "instance_on_points", "instance")
         for g in inputs["instance"]],
        scale=p.get("scale", 1.0),
        scale_attribute=p.get("scale_attribute"),
        rotation=p.get("rotation", (0, 0, 0)),
        rotation_z=p.get("rotation_z"), seed=p.get("seed", 0),
        pick_attribute=p.get("pick_attribute"),
        keep_points=bool(p.get("keep_points", False)),
        scale_values=_field_input(ctx, inputs, "scale_field", points),
        rotation_values=_field_input(ctx, inputs, "rotation_field",
                                     points),
        pick_values=_field_input(ctx, inputs, "pick_field", points))


def _n_delete(ctx, inputs, p):
    geo = _geo(inputs["geometry"], "delete", "geometry")
    name, lo, hi = p.get("attribute"), p.get("lo"), p.get("hi")
    invert, domain = bool(p.get("invert", False)), p.get("domain", "points")
    selection = inputs.get("selection")     # field socket wins
    if not name and selection is None:
        raise GeometryNodeError(
            "delete needs attribute='name' (bool, or numeric with lo/hi) "
            "or a selection field. Example: delete(geo, "
            "attribute='random', lo=0.3).")

    def keep(value):
        if isinstance(value, bool):
            result = value
        elif _is_num(value):
            result = (lo is None or value >= lo) and \
                (hi is None or value <= hi)
        else:
            raise GeometryNodeError(
                f"delete attribute '{name}' value {value!r} is not bool "
                "or number. Fix: delete on a numeric/bool attribute.")
        return not result if invert else result

    out = geo.copy()
    if domain in ("points", "all") and out.points is not None:
        if selection is not None:
            values = _field_input(ctx, inputs, "selection", geo,
                                  domain="points")
        else:
            try:
                values = out.points.attribute(name)
            except ScatterError as exc:
                raise GeometryNodeError(f"delete: {exc}") from None
        out.points = out.points.filter(
            lambda pos, i, attrs: keep(values[i]))
    if domain in ("instances", "all") and out.instances:
        if selection is not None:
            values = _field_input(ctx, inputs, "selection", geo,
                                  domain="instances")
            out.instances = [inst for inst, v
                             in zip(out.instances, values) if keep(v)]
        else:
            kept = []
            for inst in out.instances:
                if name not in inst.attributes:
                    raise GeometryNodeError(
                        f"delete: instance has no attribute '{name}'. "
                        f"Available: {sorted(inst.attributes)}. "
                        "Attributes ride from the points they were "
                        "instanced on.")
                if keep(inst.attributes[name]):
                    kept.append(inst)
            out.instances = kept
    if domain in ("faces", "vertices"):
        if out.mesh is None:
            raise GeometryNodeError(
                f"delete domain='{domain}': geometry has no mesh.")
        if selection is not None:
            values = _field_input(ctx, inputs, "selection", geo,
                                  domain=domain)
        else:
            _pos, attrs, _n = _domain_elements(geo, domain)
            if name not in attrs:
                raise GeometryNodeError(
                    f"delete: no {domain} attribute '{name}'. "
                    f"Available: {sorted(attrs)}.")
            values = attrs[name]
        keep_flags = [keep(v) for v in values]
        out.mesh = _delete_mesh_elements(out.mesh, domain, keep_flags)
        return out
    if domain not in ("points", "instances", "all"):
        raise GeometryNodeError(
            f"delete domain must be 'points', 'instances', 'faces', "
            f"'vertices' or 'all', got {domain!r}.")
    return out


def _delete_mesh_elements(mesh, domain, keep_flags):
    """Delete faces (keep vertices) or vertices (drop their faces,
    compact + remap); point/face/corner attributes follow."""
    corners = _corner_map(mesh)
    if domain == "faces":
        keep_faces = [fi for fi, k in enumerate(keep_flags) if k]
        keep_vertices = list(range(len(mesh.vertices)))
    else:
        keep_vertices = [vi for vi, k in enumerate(keep_flags) if k]
        keep_set = set(keep_vertices)
        keep_faces = [fi for fi, f in enumerate(mesh.faces)
                      if all(vi in keep_set for vi in f)]
    if not keep_faces:
        raise GeometryNodeError(
            f"delete domain='{domain}' removed every face. Fix: "
            "widen the selection (invert=True keeps the rest).")
    remap = {vi: n for n, vi in enumerate(keep_vertices)}
    corner_keep = [ci for ci, (fi, _vi) in enumerate(corners)
                   if fi in set(keep_faces)]
    attrs = {
        "point": {k: [v[vi] for vi in keep_vertices]
                  for k, v in mesh.attributes["point"].items()},
        "face": {k: [v[fi] for fi in keep_faces]
                 for k, v in mesh.attributes["face"].items()},
        "corner": {k: [v[ci] for ci in corner_keep]
                   for k, v in mesh.attributes["corner"].items()},
    }
    return IndexedMesh(
        mesh.name, [mesh.vertices[vi] for vi in keep_vertices],
        [tuple(remap[vi] for vi in mesh.faces[fi]) for fi in keep_faces],
        face_materials=[mesh.face_materials[fi] for fi in keep_faces],
        material_slots=[s.copy() for s in mesh.material_slots],
        attributes=attrs)


def _n_store_attribute(ctx, inputs, p):
    geo = _geo(inputs["geometry"], "store_attribute", "geometry")
    name = p.get("name")
    if not name:
        raise GeometryNodeError(
            "store_attribute needs name='scale'. Example: "
            "store_attribute(pts, field, name='scale').")
    domain = p.get("domain", "points")
    if domain not in ("points", "instances", "vertices", "faces",
                      "corners"):
        raise GeometryNodeError(
            f"store_attribute domain must be points/instances/vertices/"
            f"faces/corners, got {domain!r} (edges have no storage; "
            "use interpolate_attribute to corners).")
    if "field" in inputs:                 # field socket (Blender way)
        values = _field_input(ctx, inputs, "field", geo, domain=domain)
    elif domain != "points":
        raise GeometryNodeError(
            f"store_attribute domain='{domain}' needs a field socket. "
            "Fix: connect field_index/field_math to 'field'.")
    elif geo.points is None:
        raise GeometryNodeError(
            "store_attribute: geometry has no points. Fix: store on the "
            "scatter output, before instance_on_points.")
    else:
        rng = random.Random(p.get("seed", 0))
        if "random" in p:
            lo, hi = p["random"]
            values = [rng.uniform(lo, hi) for _ in geo.points.positions]
        elif "position" in p:
            axis = {"x": 0, "y": 1, "z": 2}.get(
                str(p["position"]).lower())
            if axis is None:
                raise GeometryNodeError(
                    f"store_attribute position must be 'x', 'y' or 'z', "
                    f"got {p['position']!r}.")
            values = [pos[axis] for pos in geo.points.positions]
        elif "distance_to" in p:
            target = _vec3(p["distance_to"], "distance_to")
            values = [math.dist(pos, target)
                      for pos in geo.points.positions]
        elif "value" in p:
            values = p["value"]
        else:
            raise GeometryNodeError(
                "store_attribute needs a field socket or one of value=, "
                "random=(lo, hi), position='x'|'y'|'z', "
                "distance_to=(x, y, z).")
    return capture_attribute(geo, list(values), name, domain=domain)


def _n_set_position(ctx, inputs, p):
    geo = _geo(inputs["geometry"], "set_position", "geometry")
    if p.get("domain", "points") == "vertices":
        if geo.mesh is None:
            raise GeometryNodeError(
                "set_position domain='vertices': geometry has no mesh.")
        positions = list(geo.mesh.vertices)
        if "position" in inputs:
            positions = [_vec3(v, "position field value") for v in
                         _field_input(ctx, inputs, "position", geo,
                                      domain="vertices")]
        if "offset_field" in inputs:
            offsets = _field_input(ctx, inputs, "offset_field", geo,
                                   domain="vertices")
            positions = [tuple(pos[k] + _vec3(off, "offset field")[k]
                               for k in range(3))
                         for pos, off in zip(positions, offsets)]
        offset = _vec3(p.get("offset", (0, 0, 0)), "offset")
        out = geo.copy()
        out.mesh.vertices = [tuple(pos[k] + offset[k] for k in range(3))
                             for pos in positions]
        return out
    if geo.points is None:
        raise GeometryNodeError(
            "set_position: geometry has no points. Fix: set position on "
            "the scatter output, before instance_on_points.")
    offset = _vec3(p.get("offset", (0, 0, 0)), "offset")
    if "position" in inputs or "offset_field" in inputs:
        positions = list(geo.points.positions)
        if "position" in inputs:          # absolute position field
            values = _field_input(ctx, inputs, "position", geo)
            positions = [_vec3(v, "position field value")
                         for v in values]
        if "offset_field" in inputs:      # per-point offset field
            values = _field_input(ctx, inputs, "offset_field", geo)
            positions = [tuple(pos[k] + _vec3(v, "offset field value")[k]
                               for k in range(3))
                         for pos, v in zip(positions, values)]
        out = geo.copy()
        out.points = PointCloud(
            [tuple(pos[k] + offset[k] for k in range(3))
             for pos in positions],
            {k: list(v) for k, v in geo.points.attributes.items()},
            seed=geo.points.seed)
        return out
    heights = None
    if p.get("z_attribute"):
        try:
            heights = geo.points.attribute(p["z_attribute"])
        except ScatterError as exc:
            raise GeometryNodeError(f"set_position: {exc}") from None
    out = geo.copy()
    out.points = PointCloud(
        [(x + offset[0], y + offset[1],
          (heights[i] if heights is not None else z) + offset[2])
         for i, (x, y, z) in enumerate(geo.points.positions)],
        {k: list(v) for k, v in geo.points.attributes.items()},
        seed=geo.points.seed)
    return out


def _n_mesh_to_points(ctx, inputs, p):
    geo = _geo(inputs["geometry"], "mesh_to_points", "geometry")
    baked = geo.realized(keep_points=False)
    if baked.mesh is None:
        raise GeometryNodeError(
            "mesh_to_points: geometry has no mesh. Fix: feed it a "
            "cube/plane/join of meshes.")
    mode = p.get("mode", "vertices")
    mesh = baked.mesh
    if mode == "vertices":
        positions = list(mesh.vertices)
        attrs = {"id": list(range(len(positions)))}
    elif mode == "face_centers":
        positions, normals = [], []
        for fi, face in enumerate(mesh.faces):
            positions.append(tuple(
                sum(mesh.vertices[i][k] for i in face) / len(face)
                for k in range(3)))
            normals.append(mesh.face_normal(fi))
        attrs = {"id": list(range(len(positions))), "normal": normals,
                 "material_slot": list(mesh.face_materials)}
    else:
        raise GeometryNodeError(
            f"mesh_to_points mode must be 'vertices' or 'face_centers', "
            f"got {mode!r}.")
    return Geometry(points=PointCloud(positions, attrs))


def _n_bounding_box(ctx, inputs, p):
    geo = _geo(inputs["geometry"], "bounding_box", "geometry")
    lo, hi = geo.bounds()
    size = tuple(max(hi[i] - lo[i], 1e-6) for i in range(3))
    mesh = box_mesh(p.get("name", "BoundingBox"), size=size,
                    color=p.get("color"), material=p.get("material"))
    # box_mesh is centred in x/y, base at z=0
    return Geometry(mesh=_transform_mesh(mesh, Transform(
        location=(lo[0] + size[0] / 2, lo[1] + size[1] / 2,
                  lo[2])).matrix()))


def _n_duplicate(ctx, inputs, p):
    geo = _geo(inputs["geometry"], "duplicate", "geometry")
    count = p.get("count", 2)
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise GeometryNodeError(
            f"duplicate count must be a whole number >= 1, got {count!r}. "
            "Example: duplicate(geo, count=5, offset=(1.2, 0, 0)).")
    step = Transform(_vec3(p.get("offset", (1, 0, 0)), "offset"),
                     _vec3(p.get("rotation_step", (0, 0, 0)),
                           "rotation_step"),
                     p.get("scale_step", 1.0)).matrix()
    copies, matrix = [], _IDENTITY
    for _ in range(count):
        copies.append(geo.transformed(matrix))
        matrix = _mat_mul(step, matrix)
    return join_geometry(*copies)


def _n_switch(ctx, inputs, p):
    flag = inputs.get("switch", p.get("switch", True))
    return _geo(inputs["true"] if flag else inputs["false"],
                "switch", "true" if flag else "false").copy()


def _named_join(inputs, p):
    geo = join_geometry(*[_geo(g, "join", "geometry")
                          for g in inputs["geometry"]])
    if p.get("name") and geo.mesh is not None:
        geo.mesh.name = str(p["name"])
    return geo


def _n_count(ctx, inputs, p):
    geo = _geo(inputs["geometry"], "count", "geometry")
    domain = p.get("domain", "instances")
    counts = {d: domain_size(geo, d) for d in DOMAIN_NAMES}
    if domain not in counts:
        raise GeometryNodeError(
            f"count domain must be one of {sorted(counts)}, got "
            f"{domain!r}.")
    return float(counts[domain])


def _realized_mesh(geo, node):
    baked = geo.realized(keep_points=True)
    if baked.mesh is None:
        raise GeometryNodeError(
            f"{node}: geometry has no mesh. Fix: feed it a "
            "cube/sphere/join of meshes (points alone have no surface).")
    return baked


def _n_boolean(ctx, inputs, p):
    a = _realized_mesh(_geo(inputs["geometry"], "boolean", "geometry"),
                       "boolean")
    b = _realized_mesh(_geo(inputs["operand"], "boolean", "operand"),
                       "boolean")
    try:
        mesh = _mesh_boolean(
            a.mesh, b.mesh, operation=p.get("operation", "difference"),
            resolution=p.get("resolution", 48),
            voxel_size=p.get("voxel_size"), smooth=p.get("smooth", 0.0),
            name=p.get("name"))
    except MeshOpError as exc:
        raise GeometryNodeError(f"boolean: {exc}") from None
    return Geometry(points=a.points, mesh=mesh)


def _n_remesh(ctx, inputs, p):
    geo = _realized_mesh(_geo(inputs["geometry"], "remesh", "geometry"),
                         "remesh")
    try:
        mesh = _mesh_remesh(
            geo.mesh, voxel_size=p.get("voxel_size"),
            resolution=p.get("resolution", 48), mode=p.get("mode", "voxel"),
            smooth_iterations=p.get("smooth_iterations", 0),
            name=p.get("name"))
    except MeshOpError as exc:
        raise GeometryNodeError(f"remesh: {exc}") from None
    return Geometry(points=geo.points, mesh=mesh)


def _n_subdivision(ctx, inputs, p):
    geo = _realized_mesh(
        _geo(inputs["geometry"], "subdivision", "geometry"), "subdivision")
    try:
        mesh = _mesh_subdivide(
            geo.mesh, levels=p.get("levels", 1),
            mode=p.get("mode", "catmull_clark"), name=p.get("name"))
    except MeshOpError as exc:
        raise GeometryNodeError(f"subdivision: {exc}") from None
    return Geometry(points=geo.points, mesh=mesh)


def _n_field_math(ctx, inputs, p):
    operation = p.get("operation", "add")
    a = inputs["a"]
    if not isinstance(a, Field):
        raise GeometryNodeError("field_math 'a' socket needs a field.")
    params = {}
    if operation == "clamp":
        params = {"lo": float(p.get("lo", 0.0)),
                  "hi": float(p.get("hi", 1.0))}
    return math_field(operation, a, inputs.get("b"), **params)


def _n_field_vector(ctx, inputs, p):
    parts = []
    for axis in ("x", "y", "z"):
        value = inputs.get(axis)
        parts.append(value if isinstance(value, Field)
                     else float(p.get(axis, 0.0)))
    return vector_field(*parts)


def _n_combine_vector(ctx, inputs, p):
    return tuple(float(inputs.get(axis, p.get(axis, 0.0)))
                 for axis in ("x", "y", "z"))


def _field_socket(inputs, socket, node):
    field = inputs.get(socket)
    if not isinstance(field, Field):
        raise GeometryNodeError(
            f"{node} '{socket}' socket needs a field. Fix: connect a "
            "field_position/field_index/field_math node.")
    return field


def _n_field_statistics(ctx, inputs, p):
    geo = _geo(inputs["geometry"], "field_statistics", "geometry")
    field = _field_socket(inputs, "field", "field_statistics")
    selection = inputs.get("selection")
    stats = field_statistics(field, geo, domain=p.get("domain", "points"),
                             selection=selection, zone=ctx.get("zone"))
    stat = p.get("stat", "mean")
    if stat not in stats:
        raise GeometryNodeError(
            f"field_statistics stat must be one of {sorted(stats)}, "
            f"got {stat!r}.")
    return stats[stat]


def _n_accumulate(ctx, inputs, p):
    geo = _geo(inputs["geometry"], "accumulate_field", "geometry")
    field = _field_socket(inputs, "field", "accumulate_field")
    values = accumulate_field(
        field, geo, domain=p.get("domain", "points"),
        group=inputs.get("group"), output=p.get("output", "leading"),
        zone=ctx.get("zone"))
    return captured_field(values)


def _n_sample_index(ctx, inputs, p):
    geo = _geo(inputs["geometry"], "sample_index", "geometry")
    field = _field_socket(inputs, "field", "sample_index")
    index = inputs.get("index", p.get("index", 0))
    return sample_index(field, geo, index,
                        domain=p.get("domain", "points"),
                        mode=p.get("mode", "clamp"), zone=ctx.get("zone"))


def _n_sample_nearest(ctx, inputs, p):
    geo = _geo(inputs["geometry"], "sample_nearest", "geometry")
    field = _field_socket(inputs, "field", "sample_nearest")
    position = inputs.get("position", p.get("position", (0, 0, 0)))
    return sample_nearest(field, geo, _vec3(position, "position"),
                          domain=p.get("domain", "points"),
                          zone=ctx.get("zone"))


def _n_index_of_nearest(ctx, inputs, p):
    geo = _geo(inputs["geometry"], "index_of_nearest", "geometry")
    position = inputs.get("position", p.get("position", (0, 0, 0)))
    index, _dist = index_of_nearest(
        geo, _vec3(position, "position"),
        domain=p.get("domain", "points"))
    return float(index)


def _n_blur(ctx, inputs, p):
    geo = _geo(inputs["geometry"], "blur_attribute", "geometry")
    field = _field_socket(inputs, "field", "blur_attribute")
    return blur_attribute(
        geo, field, name=p.get("name", "blurred"),
        domain=p.get("domain", "points"),
        iterations=p.get("iterations", 1), weight=p.get("weight", 0.5),
        neighbors=p.get("neighbors", 4), radius=p.get("radius"),
        zone=ctx.get("zone"))


def _n_interpolate(ctx, inputs, p):
    geo = _geo(inputs["geometry"], "interpolate_attribute", "geometry")
    field = _field_socket(inputs, "field", "interpolate_attribute")
    return interpolate_attribute(
        geo, field, p.get("from_domain", "vertices"),
        p.get("to_domain", "faces"), name=p.get("name", "interpolated"),
        zone=ctx.get("zone"))


def _n_foreach_zone(ctx, inputs, p):
    geo = _geo(inputs["geometry"], "foreach_zone", "geometry")
    return ForeachZone(
        _zone_body(p, "foreach_zone"), domain=p.get("domain", "points"),
        selection=inputs.get("selection"),
        state=p.get("state")).run(geo, _parent=ctx.get("zone"))


def _n_zone_value(ctx, inputs, p):
    name = p.get("name", "iteration")
    zone = ctx.get("zone") or {}
    if name in zone:
        value = zone[name]
        return float(value) if _is_num(value) else value
    if "default" in p:
        return float(p["default"])
    raise GeometryNodeError(
        f"zone_value '{name}' used outside a zone body. Fix: put it in "
        "a repeat/simulation/foreach body, or zone_value(name=..., "
        "default=0). Names: iteration, iterations, frame, step, "
        "delta_time, elapsed_time, index, count, plus state names.")


def _zone_body(p, node):
    if "body" not in p:
        raise GeometryNodeError(
            f"{node} needs body=<inner graph>. Fix: g.repeat(geo, "
            "iterations=4, body=lambda inner, cur: ...) or "
            "g.simulate(geo, frames=24, body=...) builds it.")
    return _body_graph(p["body"], node)


def _n_repeat_zone(ctx, inputs, p):
    geo = _geo(inputs["geometry"], "repeat_zone", "geometry")
    iterations = inputs.get("iterations", p.get("iterations", 1))
    return RepeatZone(_zone_count(iterations, "iterations"),
                      _zone_body(p, "repeat_zone"),
                      state=p.get("state")).run(
                          geo, _parent=ctx.get("zone"))


def _n_simulation_zone(ctx, inputs, p):
    geo = _geo(inputs["geometry"], "simulation_zone", "geometry")
    frames = inputs.get("frames", p.get("frames", 1))
    zone = SimulationZone(
        geo, _zone_body(p, "simulation_zone"),
        dt=p.get("dt", 1.0 / 24.0),
        start_frame=p.get("start_frame", 0), state=p.get("state"),
        substeps=p.get("substeps", 1))
    zone.reset()
    return zone.step(_zone_count(frames, "frames"),
                     _parent=ctx.get("zone"))


# type -> (output type, {socket: (type, required, multi)}, params, fn, doc)
NODE_TYPES = {
    "group_input": ("geometry", {}, {"name"}, _n_group_input,
                    "geometry supplied to evaluate(inputs=...)"),
    "value": ("value", {}, {"value"},
              lambda c, i, p: float(p.get("value", 0.0)), "a number"),
    "vector": ("vector", {}, {"value"},
               lambda c, i, p: _vec3(p.get("value", (0, 0, 0)), "vector"),
               "an (x, y, z) vector"),
    "cube": ("geometry", {}, {"name", "size", "color", "material"},
             lambda c, i, p: Geometry(mesh=box_mesh(
                 p.get("name", "Cube"), size=_vec3(p.get("size", (1, 1, 1)),
                                                   "cube size"),
                 color=p.get("color"), material=p.get("material"))),
             "box, base at z=0"),
    "plane": ("geometry", {}, {"name", "size", "color", "material"},
              lambda c, i, p: Geometry(mesh=plane_mesh(
                  p.get("name", "Plane"),
                  size=tuple(p.get("size", (2, 2))),
                  color=p.get("color"), material=p.get("material"))),
              "flat plane at z=0"),
    "cylinder": ("geometry", {},
                 {"name", "radius", "height", "sides", "color", "material"},
                 lambda c, i, p: Geometry(mesh=cylinder_mesh(
                     p.get("name", "Cylinder"), radius=p.get("radius", 0.5),
                     height=p.get("height", 1.0), sides=p.get("sides", 24),
                     color=p.get("color"), material=p.get("material"))),
                 "cylinder, base at z=0"),
    "sphere": ("geometry", {},
               {"name", "radius", "segments", "rings", "color", "material"},
               lambda c, i, p: Geometry(mesh=sphere_mesh(
                   p.get("name", "Sphere"), radius=p.get("radius", 0.5),
                   segments=p.get("segments", 24), rings=p.get("rings", 16),
                   color=p.get("color"), material=p.get("material"))),
               "sphere, base at z=0"),
    "cone": ("geometry", {},
             {"name", "radius", "height", "sides", "color", "material"},
             lambda c, i, p: Geometry(mesh=cone_mesh(
                 p.get("name", "Cone"), radius=p.get("radius", 0.5),
                 height=p.get("height", 1.0), sides=p.get("sides", 24),
                 color=p.get("color"), material=p.get("material"))),
             "cone, base at z=0"),
    "scatter": ("geometry", {},
                {"count", "density", "size", "shape", "center", "seed",
                 "min_distance", "avoid", "height", "radius",
                 "inner_radius", "on_shortfall"},
                _n_scatter, "Distribute Points (seeded, avoid/min-distance)"),
    "grid_points": ("geometry", {},
                    {"rows", "cols", "spacing", "center", "jitter", "seed"},
                    lambda c, i, p: Geometry(points=grid_points(
                        rows=p.get("rows", 3), cols=p.get("cols", 3),
                        spacing=p.get("spacing", 2.0),
                        center=tuple(p.get("center", (0, 0, 0))),
                        jitter=p.get("jitter", 0.0), seed=p.get("seed", 0))),
                    "regular grid of points"),
    "ring_points": ("geometry", {},
                    {"count", "radius", "center", "jitter", "seed", "arc"},
                    lambda c, i, p: Geometry(points=ring_points(
                        count=p.get("count", 12), radius=p.get("radius", 5.0),
                        center=tuple(p.get("center", (0, 0, 0))),
                        jitter=p.get("jitter", 0.0), seed=p.get("seed", 0),
                        arc=p.get("arc", 360.0))),
                    "points around a circle"),
    "points": ("geometry", {}, {"positions", "attributes"}, _n_points,
               "explicit point positions"),
    "transform": ("geometry",
                  {"geometry": ("geometry", True, False),
                   "translate": ("vector", False, False),
                   "scale": ("value", False, False)},
                  {"translate", "rotation", "scale", "pivot"},
                  _n_transform, "move/rotate/scale all domains"),
    "join": ("geometry", {"geometry": ("geometry", True, True)}, {"name"},
             lambda c, i, p: _named_join(i, p),
             "Join Geometry (points+mesh+instances)"),
    "instance_on_points": ("geometry",
                           {"points": ("geometry", True, False),
                            "instance": ("geometry", True, True),
                            "scale_field": ("field", False, False),
                            "rotation_field": ("field", False, False),
                            "pick_field": ("field", False, False)},
                           {"scale", "scale_attribute", "rotation",
                            "rotation_z", "seed", "pick_attribute",
                            "keep_points"},
                           _n_instance, "instance mesh(es) on points"),
    "realize": ("geometry", {"geometry": ("geometry", True, False)},
                {"keep_points"},
                lambda c, i, p: _geo(i["geometry"], "realize",
                                     "geometry").realized(
                                         bool(p.get("keep_points", True))),
                "Realize Instances into one mesh"),
    "delete": ("geometry",
               {"geometry": ("geometry", True, False),
                "selection": ("field", False, False)},
               {"attribute", "lo", "hi", "invert", "domain"}, _n_delete,
               "delete by attribute or selection field"),
    "store_attribute": ("geometry",
                        {"geometry": ("geometry", True, False),
                         "field": ("field", False, False)},
                        {"name", "value", "random", "position",
                         "distance_to", "seed", "domain"},
                        _n_store_attribute,
                        "Store Named Attribute (field socket / value / "
                        "random / position / distance_to)"),
    "set_position": ("geometry",
                     {"geometry": ("geometry", True, False),
                      "position": ("field", False, False),
                      "offset_field": ("field", False, False)},
                     {"offset", "z_attribute", "domain"}, _n_set_position,
                     "set/offset points or mesh vertices "
                     "(domain='vertices'; position/offset fields)"),
    "mesh_to_points": ("geometry", {"geometry": ("geometry", True, False)},
                       {"mode"}, _n_mesh_to_points,
                       "mesh vertices / face centers as points"),
    "bounding_box": ("geometry", {"geometry": ("geometry", True, False)},
                     {"name", "color", "material"}, _n_bounding_box,
                     "box mesh around the geometry bounds"),
    "duplicate": ("geometry", {"geometry": ("geometry", True, False)},
                  {"count", "offset", "rotation_step", "scale_step"},
                  _n_duplicate, "array: N stepped copies, joined"),
    "switch": ("geometry",
               {"true": ("geometry", True, False),
                "false": ("geometry", True, False),
                "switch": ("value", False, False)},
               {"switch"}, _n_switch, "pick one of two geometries"),
    "count": ("value", {"geometry": ("geometry", True, False)},
              {"domain"}, _n_count, "points/instances/faces as a number"),
    "boolean": ("geometry",
                {"geometry": ("geometry", True, False),
                 "operand": ("geometry", True, False)},
                {"operation", "resolution", "voxel_size", "smooth",
                 "name"},
                _n_boolean,
                "Boolean union/difference/intersect (grid-SDF, "
                "watertight; resolution=48)"),
    "remesh": ("geometry", {"geometry": ("geometry", True, False)},
               {"voxel_size", "resolution", "mode", "smooth_iterations",
                "name"},
               _n_remesh,
               "voxel Remesh (or mode='cleanup'); voxel_size=0.08"),
    "subdivision": ("geometry", {"geometry": ("geometry", True, False)},
                    {"levels", "mode", "name"}, _n_subdivision,
                    "Subdivision Surface: catmull_clark/loop/simple, "
                    "levels=1..4"),
    # -- fields ------------------------------------------------------------
    "field_position": ("field", {}, set(),
                       lambda c, i, p: position_field(),
                       "Position field (per-element xyz)"),
    "field_index": ("field", {}, set(),
                    lambda c, i, p: index_field(),
                    "Index field (0, 1, 2, ...)"),
    "field_attribute": ("field", {}, {"name", "default"},
                        lambda c, i, p: attribute_field(
                            p.get("name", ""), default=p.get("default")),
                        "Named Attribute field: name='scale'"),
    "field_random": ("field", {},
                     {"seed", "min", "max", "kind", "probability"},
                     lambda c, i, p: random_field(
                         seed=p.get("seed", 0), min=p.get("min", 0.0),
                         max=p.get("max", 1.0),
                         kind=p.get("kind", "float"),
                         probability=p.get("probability", 0.5)),
                     "Random Value field: kind float/int/bool/vector"),
    "field_constant": ("field", {}, {"value"},
                       lambda c, i, p: constant_field(p.get("value", 0.0)),
                       "constant field: value=0.5 or (0, 0, 1)"),
    "field_zone": ("field", {}, {"name", "default"},
                   lambda c, i, p: zone_field(p.get("name", "iteration"),
                                              default=p.get("default")),
                   "zone value as field (delta_time/iteration/...)"),
    "field_math": ("field",
                   {"a": ("field", True, False),
                    "b": ("field", False, False)},
                   {"operation", "lo", "hi"}, _n_field_math,
                   "field math: add/multiply/greater/clamp/length/..."),
    "field_component": ("field", {"field": ("field", True, False)},
                        {"axis"},
                        lambda c, i, p: i["field"].component(
                            p.get("axis", "z")),
                        "one axis of a vector field: axis='z'"),
    "field_vector": ("field",
                     {"x": ("field", False, False),
                      "y": ("field", False, False),
                      "z": ("field", False, False)},
                     {"x", "y", "z"}, _n_field_vector,
                     "combine xyz scalar fields into a vector field"),
    "combine_vector": ("vector",
                       {"x": ("value", False, False),
                        "y": ("value", False, False),
                        "z": ("value", False, False)},
                       {"x", "y", "z"}, _n_combine_vector,
                       "combine xyz values into a vector"),
    "field_normal": ("field", {}, set(),
                     lambda c, i, p: normal_field(),
                     "Normal field (mesh/instance/point/edge)"),
    "field_id": ("field", {}, set(), lambda c, i, p: id_field(),
                 "ID field ('id' attribute or index)"),
    "field_noise": ("field", {}, {"seed", "scale", "octaves"},
                    lambda c, i, p: noise_field(
                        seed=p.get("seed", 0), scale=p.get("scale", 1.0),
                        octaves=p.get("octaves", 4)),
                    "Noise Texture field at position, 0..1 fBm"),
    "field_switch": ("field",
                     {"condition": ("field", True, False),
                      "true": ("field", True, False),
                      "false": ("field", True, False)},
                     set(),
                     lambda c, i, p: switch_field(i["condition"],
                                                  i["true"], i["false"]),
                     "Switch field: per-element pick by condition"),
    "field_map_range": ("field", {"field": ("field", True, False)},
                        {"from_min", "from_max", "to_min", "to_max",
                         "clamp", "smooth"},
                        lambda c, i, p: i["field"].map_range(
                            p.get("from_min", 0.0), p.get("from_max", 1.0),
                            p.get("to_min", 0.0), p.get("to_max", 1.0),
                            clamp=p.get("clamp", True),
                            smooth=p.get("smooth", False)),
                        "Map Range field remap"),
    "field_curve": ("field", {"field": ("field", True, False)},
                    {"points"},
                    lambda c, i, p: i["field"].curve(
                        p.get("points", [(0, 0), (1, 1)])),
                    "Float Curve field: points=[(x, y), ...]"),
    "field_statistics": ("value",
                         {"geometry": ("geometry", True, False),
                          "field": ("field", True, False),
                          "selection": ("field", False, False)},
                         {"domain", "stat"}, _n_field_statistics,
                         "Field Min/Max/mean/median/stddev/... as value"),
    "accumulate_field": ("field",
                         {"geometry": ("geometry", True, False),
                          "field": ("field", True, False),
                          "group": ("field", False, False)},
                         {"domain", "output"}, _n_accumulate,
                         "Accumulate Field: leading/trailing/total, "
                         "optional group field"),
    "sample_index": ("value",
                     {"geometry": ("geometry", True, False),
                      "field": ("field", True, False),
                      "index": ("value", False, False)},
                     {"domain", "index", "mode"}, _n_sample_index,
                     "Sample Index / Evaluate at Index"),
    "sample_nearest": ("value",
                       {"geometry": ("geometry", True, False),
                        "field": ("field", True, False),
                        "position": ("vector", False, False)},
                       {"domain", "position"}, _n_sample_nearest,
                       "Sample Nearest field value at a position"),
    "index_of_nearest": ("value",
                         {"geometry": ("geometry", True, False),
                          "position": ("vector", False, False)},
                         {"domain", "position"}, _n_index_of_nearest,
                         "Index of Nearest element to a position"),
    "blur_attribute": ("geometry",
                       {"geometry": ("geometry", True, False),
                        "field": ("field", True, False)},
                       {"name", "domain", "iterations", "weight",
                        "neighbors", "radius"}, _n_blur,
                       "Blur Attribute: neighbour smoothing, stored"),
    "interpolate_attribute": ("geometry",
                              {"geometry": ("geometry", True, False),
                               "field": ("field", True, False)},
                              {"name", "from_domain", "to_domain"},
                              _n_interpolate,
                              "Interpolate attribute between domains, "
                              "stored on to_domain"),
    "domain_size": ("value", {"geometry": ("geometry", True, False)},
                    {"domain"},
                    lambda c, i, p: float(domain_size(
                        _geo(i["geometry"], "domain_size", "geometry"),
                        p.get("domain", "points"))),
                    "Domain Size: element count of a domain"),
    # -- zones -------------------------------------------------------------
    "zone_value": ("value", {}, {"name", "default"}, _n_zone_value,
                   "iteration/frame/delta_time/index/state inside a "
                   "zone body"),
    "repeat_zone": ("geometry",
                    {"geometry": ("geometry", True, False),
                     "iterations": ("value", False, False)},
                    {"iterations", "body", "state"}, _n_repeat_zone,
                    "Repeat Zone: body graph fed back N times "
                    "(g.repeat builds the body; state= sockets)"),
    "simulation_zone": ("geometry",
                        {"geometry": ("geometry", True, False),
                         "frames": ("value", False, False)},
                        {"frames", "dt", "start_frame", "body", "state",
                         "substeps"},
                        _n_simulation_zone,
                        "Simulation Zone: bake body graph frame by "
                        "frame (g.simulate builds the body; substeps=)"),
    "foreach_zone": ("geometry",
                     {"geometry": ("geometry", True, False),
                      "selection": ("field", False, False)},
                     {"domain", "body", "state"}, _n_foreach_zone,
                     "Foreach Geometry Element Zone: body per element, "
                     "outputs joined (g.foreach builds the body)"),
}
# friendly aliases (Blender names)
_ALIASES = {"distribute_points": "scatter", "join_geometry": "join",
            "realize_instances": "realize", "box": "cube",
            "delete_geometry": "delete", "array": "duplicate",
            "mesh_boolean": "boolean", "subdivide": "subdivision",
            "subdiv": "subdivision", "subsurf": "subdivision",
            "position": "field_position", "index": "field_index",
            "named_attribute": "field_attribute",
            "random_value": "field_random",
            "capture_attribute": "store_attribute",
            "sim_zone": "simulation_zone",
            "evaluate_at_index": "sample_index",
            "field_min_max": "field_statistics",
            "statistics": "field_statistics",
            "foreach_element_zone": "foreach_zone",
            "normal": "field_normal", "id": "field_id",
            "noise_texture": "field_noise",
            "map_range": "field_map_range",
            "float_curve": "field_curve"}


def _node_type(name):
    key = _ALIASES.get(str(name), str(name))
    if key not in NODE_TYPES:
        raise GeometryNodeError(
            f"Unknown node type '{name}'.{_suggest(key, NODE_TYPES)} "
            f"Valid: {', '.join(sorted(NODE_TYPES))}.")
    return key


class NodeRef:
    """Handle to one node; ``ref.evaluate()``, ``a + b`` joins."""
    __slots__ = ("graph", "id")

    def __init__(self, graph, node_id):
        self.graph, self.id = graph, node_id

    @property
    def type(self):
        return self.graph.nodes[self.id]["type"]

    def evaluate(self, inputs=None):
        return self.graph.evaluate(self, inputs=inputs)

    def __add__(self, other):
        return self.graph.join(self, other)

    def __repr__(self):
        return f"<{self.type} '{self.id}'>"


class GeometryNodes:
    """A geometry node graph: add nodes, connect sockets, evaluate."""

    def __init__(self, name="GeometryNodes"):
        self.name = str(name)
        self.nodes = {}          # id -> {"type", "params"}
        self.links = []          # {"from", "to", "socket"}
        self.output = None
        self.last_evaluated = None
        self.last_stats = {}

    # -- building ----------------------------------------------------------
    def add_node(self, node_type, node_id=None, **params):
        node_type = _node_type(node_type)
        allowed = NODE_TYPES[node_type][2]
        unknown = sorted(set(params) - allowed)
        if unknown:
            raise GeometryNodeError(
                f"node '{node_type}' has no param(s) {unknown}."
                f"{_suggest(unknown[0], allowed)} "
                f"Valid: {', '.join(sorted(allowed)) or '(none)'}.")
        if node_id is None:
            node_id, n = node_type, 1
            while node_id in self.nodes:
                node_id = f"{node_type}.{n:03d}"
                n += 1
        if isinstance(params.get("body"), (GeometryNodes, NodeRef)):
            body = params["body"]
            if isinstance(body, NodeRef):
                data = body.graph.to_dict()
                data["output"] = body.id
                params["body"] = data
            else:
                params["body"] = body.to_dict()
        node_id = str(node_id)
        if node_id in self.nodes:
            raise GeometryNodeError(
                f"duplicate node id '{node_id}'. Fix: give each node a "
                "unique id, or omit it for an auto id.")
        self.nodes[node_id] = {"type": node_type, "params": dict(params)}
        return NodeRef(self, node_id)

    def _id_of(self, ref, what="node"):
        node_id = ref.id if isinstance(ref, NodeRef) else str(ref)
        if isinstance(ref, NodeRef) and ref.graph is not self:
            raise GeometryNodeError(
                f"{what} {ref!r} belongs to another graph. Fix: build "
                "both nodes in one GeometryNodes graph.")
        if node_id not in self.nodes:
            raise GeometryNodeError(
                f"no node '{node_id}'.{_suggest(node_id, self.nodes)} "
                f"Nodes: {', '.join(self.nodes) or '(none yet)'}.")
        return node_id

    def connect(self, source, target, socket="geometry"):
        src, dst = self._id_of(source, "source"), self._id_of(target,
                                                              "target")
        sockets = NODE_TYPES[self.nodes[dst]["type"]][1]
        if socket not in sockets:
            raise GeometryNodeError(
                f"node '{dst}' ({self.nodes[dst]['type']}) has no input "
                f"socket '{socket}'.{_suggest(socket, sockets)} "
                f"Sockets: {', '.join(sockets) or '(none)'}.")
        want, _required, multi = sockets[socket]
        got = NODE_TYPES[self.nodes[src]["type"]][0]
        if got != want:
            raise GeometryNodeError(
                f"type mismatch: '{src}' outputs {got}, socket "
                f"'{dst}.{socket}' needs {want}. Fix: connect a {want} "
                f"node (e.g. {'value' if want == 'value' else want}).")
        existing = [l for l in self.links
                    if l["to"] == dst and l["socket"] == socket]
        if any(l["from"] == src for l in existing):
            raise GeometryNodeError(
                f"'{src}' is already connected to '{dst}.{socket}'.")
        if existing and not multi:
            raise GeometryNodeError(
                f"socket '{dst}.{socket}' already has input "
                f"'{existing[0]['from']}' and takes only one. Fix: "
                "disconnect it first, or use a join node.")
        self.links.append({"from": src, "to": dst, "socket": socket})
        return NodeRef(self, dst)

    def disconnect(self, source, target, socket="geometry"):
        src, dst = self._id_of(source), self._id_of(target)
        before = len(self.links)
        self.links = [l for l in self.links if not (
            l["from"] == src and l["to"] == dst and l["socket"] == socket)]
        if len(self.links) == before:
            raise GeometryNodeError(
                f"no link '{src}' -> '{dst}.{socket}' to disconnect.")
        return NodeRef(self, dst)

    def set_output(self, ref):
        self.output = self._id_of(ref, "output")
        return NodeRef(self, self.output)

    def _zone_node(self, node_type, source, body, params, node_id):
        """body: lambda(inner, current_ref) -> ref, or inner graph/dict.
        Inside the body, ``current`` is the geometry fed back each
        iteration/frame; zone_value/field_zone read the zone state."""
        if callable(body):
            inner = GeometryNodes(f"{node_type}_body")
            current = inner.group_input(name="geometry")
            out = body(inner, current)
            if not isinstance(out, NodeRef) or out.graph is not inner:
                raise GeometryNodeError(
                    f"{node_type} body must return a node from the "
                    f"inner graph, got {out!r}. Example: body=lambda "
                    "inner, cur: inner.transform(cur, "
                    "translate=(1, 0, 0)).")
            inner.set_output(out)
            body = inner
        ref = self.add_node(node_type, node_id, body=body, **params)
        self.connect(source, ref, "geometry")
        return ref

    def repeat(self, source, iterations=1, body=None, id=None,
               state=None):
        """Repeat Zone node: ``body(inner, cur)`` runs ``iterations``
        times, output fed back in.  zone_value('iteration') inside;
        state={...} adds readable state sockets."""
        if body is None:
            raise GeometryNodeError(
                "repeat needs body=lambda inner, cur: .... Example: "
                "g.repeat(geo, iterations=4, body=lambda inner, cur: "
                "inner.transform(cur, translate=(1, 0, 0))).")
        params = {"iterations": iterations}
        if state is not None:
            params["state"] = state
        return self._zone_node("repeat_zone", source, body, params, id)

    def foreach(self, source, body=None, domain="points",
                selection=None, state=None, id=None):
        """Foreach Geometry Element Zone node: ``body(inner, element)``
        runs per element of ``domain`` (element is one point /
        instance / vertex-point / face mesh), outputs joined.
        zone_value('index'/'count') inside; selection is a field ref."""
        if body is None:
            raise GeometryNodeError(
                "foreach needs body=lambda inner, element: .... "
                "Example: g.foreach(pts, domain='points', body=lambda "
                "inner, el: inner.instance_on_points(el, "
                "inner.cube(size=(0.2, 0.2, 1)))).")
        params = {"domain": domain}
        if state is not None:
            params["state"] = state
        ref = self._zone_node("foreach_zone", source, body, params, id)
        if selection is not None:
            self.connect(selection, ref, "selection")
        return ref

    def simulate(self, source, body=None, frames=1, dt=1.0 / 24.0,
                 start_frame=0, id=None, state=None, substeps=1):
        """Simulation Zone node: bake ``body(inner, cur)`` for
        ``frames`` steps of ``dt``.  zone_value('frame'/'delta_time'/
        'elapsed_time') and field_zone(...) inside the body."""
        if body is None:
            raise GeometryNodeError(
                "simulate needs body=lambda inner, cur: .... Example: "
                "g.simulate(pts, frames=24, dt=1/24, body=lambda "
                "inner, cur: inner.set_position(cur, "
                "offset=(0, 0, -0.1))).")
        params = {"frames": frames, "dt": dt,
                  "start_frame": start_frame, "substeps": substeps}
        if state is not None:
            params["state"] = state
        return self._zone_node("simulation_zone", source, body,
                               params, id)

    def __getattr__(self, name):
        # fluent builder: g.scatter(count=..), g.join(a, b),
        # g.instance_on_points(pts, tree, seed=1) -- positional args fill
        # input sockets in declaration order (multi sockets take the rest)
        if name.startswith("_") or _ALIASES.get(name, name) not in NODE_TYPES:
            raise AttributeError(name)
        node_type = _node_type(name)
        sockets = list(NODE_TYPES[node_type][1])

        def build(*refs, **params):
            node_id = params.pop("id", None)
            # socket refs passed as kwargs: set_position(geo,
            # offset_field=field_ref), delete(geo, selection=ref),
            # instance_on_points(..., scale_field=ref)
            socket_refs = {socket: params.pop(socket)
                           for socket in sockets
                           if isinstance(params.get(socket), NodeRef)}
            ref = self.add_node(node_type, node_id, **params)
            if node_type == "join":
                for source in refs:
                    self.connect(source, ref, "geometry")
                return ref
            if node_type == "instance_on_points":
                if len(refs) < 2:
                    raise GeometryNodeError(
                        "instance_on_points(points, instance, ...) needs "
                        "both. Example: g.instance_on_points(pts, tree).")
                self.connect(refs[0], ref, "points")
                for source in refs[1:]:
                    self.connect(source, ref, "instance")
                for socket, source in socket_refs.items():
                    self.connect(source, ref, socket)
                return ref
            if len(refs) > len(sockets):
                raise GeometryNodeError(
                    f"{node_type} takes {len(sockets)} input(s) "
                    f"{sockets}, got {len(refs)}.")
            for source, socket in zip(refs, sockets):
                self.connect(source, ref, socket)
            for socket, source in socket_refs.items():
                self.connect(source, ref, socket)
            return ref

        return build

    # -- evaluation ----------------------------------------------------------
    def evaluate(self, output=None, inputs=None, _zone=None):
        """Evaluate one output node (default: set_output / the only sink).
        Returns Geometry (or a number/vector for value/vector nodes).
        ``last_stats`` records evaluation order + per-node counts."""
        if output is not None:
            out_id = self._id_of(output, "output")
        elif self.output is not None:
            out_id = self.output
        else:
            used = {l["from"] for l in self.links}
            sinks = [n for n in self.nodes if n not in used]
            if len(sinks) != 1:
                raise GeometryNodeError(
                    f"evaluate() needs an output: graph has "
                    f"{len(sinks)} unconnected outputs {sinks}. Fix: "
                    "evaluate(ref) or set_output(ref).")
            out_id = sinks[0]
        ctx = {"inputs": dict(inputs or {}), "zone": dict(_zone or {})}
        cache, order, stack = {}, [], []

        def visit(node_id):
            if node_id in cache:
                return cache[node_id]
            if node_id in stack:
                cycle = stack[stack.index(node_id):] + [node_id]
                raise GeometryNodeError(
                    f"node graph cycle: {' -> '.join(cycle)}. Fix: "
                    "remove one link in the loop (geometry nodes are a "
                    "DAG; use repeat_zone for repetition, switch for "
                    "choice).")
            stack.append(node_id)
            node = self.nodes[node_id]
            _out, sockets, _params, fn, _doc = NODE_TYPES[node["type"]]
            values = {}
            for socket, (_type, required, multi) in sockets.items():
                sources = [l["from"] for l in self.links
                           if l["to"] == node_id and l["socket"] == socket]
                if not sources:
                    if required:
                        raise GeometryNodeError(
                            f"node '{node_id}' ({node['type']}) input "
                            f"'{socket}' is not connected. Fix: "
                            f"g.connect(source, '{node_id}', '{socket}').")
                    continue
                values[socket] = [visit(s) for s in sources] if multi \
                    else visit(sources[0])
            try:
                result = fn(ctx, values, node["params"])
            except GeometryNodeError:
                raise
            except Exception as exc:      # scatter / scene_graph errors
                raise GeometryNodeError(
                    f"node '{node_id}' ({node['type']}): {exc}") from None
            stack.pop()
            cache[node_id] = result
            order.append(node_id)
            return result

        result = visit(out_id)
        self.last_evaluated = out_id   # evaluating a sub-node must
        # not clobber the graph's set output
        self.last_stats = {
            "output": out_id, "order": order,
            "nodes": {n: {"type": self.nodes[n]["type"],
                          **(cache[n].describe()
                             if isinstance(cache[n], Geometry)
                             else {"field": cache[n].spec}
                             if isinstance(cache[n], Field)
                             else {"value": cache[n]})}
                      for n in order},
        }
        return result

    # -- serialisation -------------------------------------------------------
    def to_dict(self):
        data = {"format": "ashen-geometry-nodes", "version": 1,
                "name": self.name,
                "output": self.output or self.last_evaluated,
                "nodes": [{"id": n, "type": v["type"],
                           "params": v["params"]}
                          for n, v in self.nodes.items()],
                "links": [dict(l) for l in self.links]}
        try:
            json.dumps(data)
        except (TypeError, ValueError) as exc:
            raise GeometryNodeError(
                f"graph is not JSON-serialisable ({exc}). Fix: node "
                "params must be numbers/strings/lists (no callables).") \
                from None
        return data

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or \
                data.get("format") not in (None, "ashen-geometry-nodes"):
            raise GeometryNodeError(
                "not a geometry-nodes dict. Fix: pass graph.to_dict().")
        graph = cls(data.get("name", "GeometryNodes"))
        for node in data.get("nodes") or []:
            graph.add_node(node["type"], node["id"],
                           **(node.get("params") or {}))
        for link in data.get("links") or []:
            graph.connect(link["from"], link["to"],
                          link.get("socket", "geometry"))
        if data.get("output"):
            graph.set_output(data["output"])
        return graph

    def describe(self):
        return {"name": self.name, "nodes": len(self.nodes),
                "links": len(self.links), "output": self.output,
                "types": sorted({v["type"] for v in self.nodes.values()})}

    def __repr__(self):
        return (f"GeometryNodes({self.name!r}, {len(self.nodes)} nodes, "
                f"{len(self.links)} links)")


def forest_graph(count=60, seed=7, size=(24.0, 16.0)):
    """Preset graph: scatter -> store scale -> instance pine/oak -> join
    ground + rocks.  Returns (graph, output_ref); evaluate it yourself
    so the graph stays inspectable/editable."""
    g = GeometryNodes("forest")
    # spacing that stays feasible (and fast) as count grows
    spacing = min(1.3, 0.55 * math.sqrt(size[0] * size[1] / max(count, 1)))
    pts = g.scatter(count=count, size=size, seed=seed,
                    min_distance=round(spacing, 3),
                    avoid=[(0, 0, 3.5)], id="tree_points")
    pts = g.store_attribute(pts, name="scale", random=(0.7, 1.5),
                            seed=seed + 1, id="tree_scale")
    pine = g.join(
        g.cylinder(radius=0.09, height=1.1, sides=10, color="brown",
                   id="pine_trunk"),
        g.transform(g.cone(radius=0.85, height=2.6, sides=12,
                           color="green", id="pine_canopy"),
                    translate=(0, 0, 0.9), id="pine_lift"),
        id="pine", name="Pine")
    oak = g.join(
        g.cylinder(radius=0.11, height=1.3, sides=10, color="brown",
                   id="oak_trunk"),
        g.transform(g.sphere(radius=1.0, segments=14, rings=10,
                             color="teal", id="oak_canopy"),
                    translate=(0, 0, 1.1), id="oak_lift"),
        id="oak", name="Oak")
    trees = g.instance_on_points(pts, pine, oak, scale_attribute="scale",
                                 rotation_z=(0, 360), seed=seed + 2,
                                 id="trees")
    rock_pts = g.scatter(count=max(6, count // 4), size=size,
                         seed=seed + 3, avoid=[(0, 0, 2.5)],
                         id="rock_points")
    rocks = g.instance_on_points(
        rock_pts,
        g.sphere(radius=0.35, segments=10, rings=7, color="stone",
                 id="rock"),
        scale=(0.6, 1.6), rotation_z=(0, 360), seed=seed + 4, id="rocks")
    ground = g.plane(size=size, color="sage", id="ground")
    out = g.join(trees, rocks, ground, id="output")
    g.set_output(out)
    return g, out


def cheat_sheet():
    lines = ["GeometryNodes lite -- node types (g.<type>(inputs, **params)):",
             ""]
    for name in sorted(NODE_TYPES):
        out, sockets, params, _fn, doc = NODE_TYPES[name]
        ins = ", ".join(sockets) or "-"
        lines.append(f"  {name:20s} in[{ins}] -> {out}: {doc}")
        if params:
            lines.append(f"  {'':20s} params: {', '.join(sorted(params))}")
    lines += ["",
              "  g = GeometryNodes(); pts = g.scatter(count=60, seed=7)",
              "  tree = g.cone(radius=0.85, height=2.6, color='green')",
              "  geo = g.evaluate(g.instance_on_points(pts, tree))",
              "  geo.describe(); geo.realized(); geo.to_scene_graph()"]
    return "\n".join(lines)


# ================================================================ breadth
# Node breadth: mirror/array/torus/grid/decimate/solidify/scatter-on-
# surface/curve-tube/text/bounding-sphere nodes + plain geometry ops.
# Registered into NODE_TYPES so the fluent builder (g.<node>) and JSON
# round-trip pick them up like every built-in node.

def _check_geo(geo, what="geometry"):
    if not isinstance(geo, Geometry):
        raise GeometryNodeError(f"{what} must be a Geometry, got {geo!r}. "
                                "Example: g.evaluate(g.cube()).")
    return geo


def geometry_center(geo):
    lo, hi = _check_geo(geo).bounds()
    return tuple((lo[i] + hi[i]) / 2 for i in range(3))


def geometry_size(geo):
    lo, hi = _check_geo(geo).bounds()
    return tuple(hi[i] - lo[i] for i in range(3))


def center_geometry(geo, ground=False):
    """Move geometry so its bounds centre is the origin (ground=True:
    centre in XY, base on z=0 -- the drop-it-in-the-scene placement)."""
    lo, hi = _check_geo(geo).bounds()
    dx, dy = -(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2
    dz = -lo[2] if ground else -(lo[2] + hi[2]) / 2
    return transform_geometry(geo, translate=(dx, dy, dz))


def scale_to_fit(geo, size=1.0, ground=False):
    """Uniformly scale so the largest bounds dimension equals ``size``."""
    if not _is_num(size) or size <= 0:
        raise GeometryNodeError(f"scale_to_fit size must be > 0, got {size!r}")
    biggest = max(geometry_size(geo))
    if biggest <= 0:
        raise GeometryNodeError("scale_to_fit: geometry has zero size")
    centre = geometry_center(geo)
    out = transform_geometry(geo, scale=size / biggest, pivot=centre)
    return center_geometry(out, ground=ground)


def mirror_geometry(geo, axis="x", plane=0.0, merge=True):
    """Mirror Geometry (points+mesh+instances); merge joins both halves."""
    _check_geo(geo)
    if axis not in "xyz":
        raise GeometryNodeError(f"mirror axis must be x/y/z, got {axis!r}")
    scale = [1.0, 1.0, 1.0]
    scale["xyz".index(axis)] = -1.0
    pivot = [0.0, 0.0, 0.0]
    pivot["xyz".index(axis)] = float(plane)
    mirrored = transform_geometry(geo, scale=tuple(scale), pivot=tuple(pivot))
    return join_geometry(geo, mirrored) if merge else mirrored


def array_geometry(geo, count=3, offset=(1.0, 0, 0)):
    """Linear array of whole Geometry (instances stay unrealized)."""
    _check_geo(geo)
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise GeometryNodeError(f"array count must be >= 1, got {count!r}")
    off = _vec3(offset, "offset")
    return join_geometry(*[transform_geometry(
        geo, translate=tuple(off[k] * i for k in range(3)))
        for i in range(count)])


def radial_array_geometry(geo, count=8, center=(0, 0, 0), angle=360.0):
    """Copies rotated about Z through ``center`` (full circle default)."""
    _check_geo(geo)
    if not isinstance(count, int) or count < 1:
        raise GeometryNodeError(f"radial count must be >= 1, got {count!r}")
    full = abs(abs(angle) - 360.0) < 1e-9
    step = angle / count if full else (angle / (count - 1) if count > 1 else 0)
    return join_geometry(*[transform_geometry(
        geo, rotation=(0, 0, step * i), pivot=_vec3(center, "center"))
        for i in range(count)])


def torus_mesh(name="Torus", major_radius=1.0, minor_radius=0.3,
               major_segments=32, minor_segments=16, color=None,
               material=None):
    """Indexed torus in the XY plane (axis Z), UVs around both rings."""
    for v, what in ((major_radius, "major_radius"),
                    (minor_radius, "minor_radius")):
        if not _is_num(v) or v <= 0:
            raise GeometryNodeError(f"torus {what} must be > 0, got {v!r}")
    if major_segments < 3 or minor_segments < 3:
        raise GeometryNodeError("torus segments must be >= 3")
    verts, faces, uvs = [], [], []
    for i in range(major_segments):
        a = math.tau * i / major_segments
        for j in range(minor_segments):
            b = math.tau * j / minor_segments
            r = major_radius + minor_radius * math.cos(b)
            verts.append((r * math.cos(a), r * math.sin(a),
                          minor_radius * math.sin(b)))
    for i in range(major_segments):
        for j in range(minor_segments):
            i2, j2 = (i + 1) % major_segments, (j + 1) % minor_segments
            a = i * minor_segments + j
            b = i2 * minor_segments + j
            c = i2 * minor_segments + j2
            d = i * minor_segments + j2
            faces.append((a, b, c, d))
            uvs += [(i / major_segments, j / minor_segments),
                    ((i + 1) / major_segments, j / minor_segments),
                    ((i + 1) / major_segments, (j + 1) / minor_segments),
                    (i / major_segments, (j + 1) / minor_segments)]
    return IndexedMesh(name, verts, faces, uv_layers={"UVMap": uvs},
                       material_slots=[MaterialSlot(material, color=color)])


def grid_mesh(name="Grid", size=(10.0, 10.0), resolution=(16, 16),
              height=None, color=None, material=None):
    """Subdivided ground grid; ``height`` fn(x,y)->z or noise amplitude
    via height=('noise', amplitude, seed, scale)."""
    w, d = float(size[0]), float(size[1])
    nx, ny = int(resolution[0]), int(resolution[1])
    if w <= 0 or d <= 0 or nx < 1 or ny < 1:
        raise GeometryNodeError("grid needs size > 0 and resolution >= 1")
    noise = None
    if isinstance(height, (tuple, list)) and height and height[0] == "noise":
        from .scatter import value_noise
        amp = float(height[1]) if len(height) > 1 else 1.0
        seed = height[2] if len(height) > 2 else 0
        scale = float(height[3]) if len(height) > 3 else 0.15
        noise = lambda x, y: amp * (value_noise(x, y, seed, scale) - 0.5) * 2
    verts, faces, uvs = [], [], []
    for iy in range(ny + 1):
        for ix in range(nx + 1):
            x, y = -w / 2 + w * ix / nx, -d / 2 + d * iy / ny
            z = noise(x, y) if noise else (height(x, y) if callable(height)
                                           else 0.0)
            verts.append((x, y, float(z)))
    for iy in range(ny):
        for ix in range(nx):
            a = iy * (nx + 1) + ix
            faces.append((a, a + 1, a + nx + 2, a + nx + 1))
            uvs += [(ix / nx, iy / ny), ((ix + 1) / nx, iy / ny),
                    ((ix + 1) / nx, (iy + 1) / ny), (ix / nx, (iy + 1) / ny)]
    return IndexedMesh(name, verts, faces, uv_layers={"UVMap": uvs},
                       material_slots=[MaterialSlot(material, color=color)])


def scatter_on_geometry(geo, count=100, seed=0):
    """Distribute points on the realized mesh surface (area-weighted),
    with a ``normal`` point attribute -- scatter on faces, the thing
    ground-shape scatter cannot do."""
    from .scatter import points_on_surface
    baked = _check_geo(geo).realized(keep_points=False)
    if baked.mesh is None:
        raise GeometryNodeError("scatter_on_geometry: no mesh surface; "
                                "feed it a cube/sphere/join of meshes")
    cloud = points_on_surface(count, baked.mesh.vertices, baked.mesh.faces,
                              seed=seed)
    return Geometry(points=cloud)


def curve_tube_geometry(points, radius=0.1, sides=10, color=None,
                        name="CurveTube"):
    """Tube mesh along a polyline path (rails, pipes, vines)."""
    from .curves import tube_along_points
    tube = tube_along_points([_vec3(p, "path point") for p in points],
                             radius=radius, sides=sides, name=name)
    return Geometry(mesh=IndexedMesh(
        name, list(tube.vertices), list(tube.faces),
        material_slots=[MaterialSlot(None, color=color)]))


def text_geometry(text, size=1.0, depth=0.2, color=None, **kwargs):
    """Real extruded text as Geometry (text3d glyphs -> IndexedMesh)."""
    from .text3d import text_object
    obj = text_object(text, size=size, depth=depth, **kwargs)
    mesh = obj.mesh
    uvs = []
    if mesh.uvs:
        for face in mesh.faces:
            uvs += [mesh.uvs[i] for i in face]
    return Geometry(mesh=IndexedMesh(
        mesh.name, list(mesh.vertices), list(mesh.faces),
        uv_layers={"UVMap": uvs} if uvs else None,
        material_slots=[MaterialSlot(None, color=color)]))


def _mesh_op_geometry(geo, fn, what):
    baked = _check_geo(geo).realized(keep_points=True)
    if baked.mesh is None:
        raise GeometryNodeError(f"{what}: geometry has no mesh")
    try:
        return Geometry(points=baked.points, mesh=fn(baked.mesh))
    except Exception as exc:
        raise GeometryNodeError(f"{what}: {exc}") from None


def decimate_geometry(geo, cell_size=0.1):
    from .mesh_ops import decimate_mesh
    return _mesh_op_geometry(geo, lambda m: decimate_mesh(m, cell_size),
                             "decimate")


def solidify_geometry(geo, thickness=0.05):
    from .mesh_ops import solidify_mesh
    return _mesh_op_geometry(geo, lambda m: solidify_mesh(m, thickness),
                             "solidify")


def triangulate_geometry(geo):
    from .mesh_ops import triangulate_mesh
    return _mesh_op_geometry(geo, triangulate_mesh, "triangulate")


def merge_by_distance_geometry(geo, tolerance=1e-6):
    """Weld close vertices (Blender Merge by Distance)."""
    from .mesh_ops import weld
    return _mesh_op_geometry(geo, lambda m: weld(m, tolerance),
                             "merge_by_distance")


def separate_geometry(geo):
    """Loose parts as a list of Geometry (largest first)."""
    from .mesh_ops import separate_loose_parts
    baked = _check_geo(geo).realized(keep_points=False)
    if baked.mesh is None:
        raise GeometryNodeError("separate_geometry: no mesh to separate")
    return [Geometry(mesh=m) for m in separate_loose_parts(baked.mesh)]


def bounding_sphere_geometry(geo, color=None):
    """Sphere mesh bounding the geometry (proxy/collision hull)."""
    lo, hi = _check_geo(geo).bounds()
    centre = tuple((lo[i] + hi[i]) / 2 for i in range(3))
    radius = max(math.dist(centre, corner) for corner in
                 [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                  for z in (lo[2], hi[2])])
    mesh = sphere_mesh("BoundingSphere", radius=max(radius, 1e-6),
                       segments=20, rings=14, color=color)
    # sphere_mesh is centred at origin? place by bounds centre either way
    mlo, mhi = mesh.bounds()
    mc = tuple((mlo[i] + mhi[i]) / 2 for i in range(3))
    return Geometry(mesh=_transform_mesh(mesh, Transform(
        location=tuple(centre[i] - mc[i] for i in range(3))).matrix()))


def geometry_stats(geo):
    """Counts + bounds + realized volume/area (0 when no mesh)."""
    from .mesh_ops import is_closed, mesh_area, mesh_volume
    _check_geo(geo)
    info = geo.describe()
    baked = geo.realized(keep_points=False)
    if baked.mesh is not None:
        info["volume"] = mesh_volume(baked.mesh)
        info["area"] = mesh_area(baked.mesh)
        info["closed"] = is_closed(baked.mesh)
    else:
        info.update(volume=0.0, area=0.0, closed=False)
    if not geo.is_empty():
        info["center"] = geometry_center(geo)
        info["size"] = geometry_size(geo)
    return info


# -- node handlers -------------------------------------------------------
def _geo_in(inputs, node):
    return _geo(inputs["geometry"], node, "geometry")


def _n_mirror(ctx, inputs, p):
    return mirror_geometry(_geo_in(inputs, "mirror"), p.get("axis", "x"),
                           p.get("plane", 0.0), p.get("merge", True))


def _n_radial_array(ctx, inputs, p):
    return radial_array_geometry(_geo_in(inputs, "radial_array"),
                                 p.get("count", 8), p.get("center", (0, 0, 0)),
                                 p.get("angle", 360.0))


def _n_center(ctx, inputs, p):
    return center_geometry(_geo_in(inputs, "center"), p.get("ground", False))


def _n_scale_to_fit(ctx, inputs, p):
    return scale_to_fit(_geo_in(inputs, "scale_to_fit"), p.get("size", 1.0),
                        p.get("ground", False))


def _n_torus(ctx, inputs, p):
    return Geometry(mesh=torus_mesh(
        p.get("name", "Torus"), p.get("major_radius", 1.0),
        p.get("minor_radius", 0.3), p.get("major_segments", 32),
        p.get("minor_segments", 16), color=p.get("color"),
        material=p.get("material")))


def _n_grid(ctx, inputs, p):
    height = None
    if p.get("amplitude"):
        height = ("noise", p["amplitude"], p.get("seed", 0),
                  p.get("noise_scale", 0.15))
    return Geometry(mesh=grid_mesh(
        p.get("name", "Grid"), p.get("size", (10.0, 10.0)),
        p.get("resolution", (16, 16)), height=height,
        color=p.get("color"), material=p.get("material")))


def _n_scatter_surface(ctx, inputs, p):
    return scatter_on_geometry(_geo_in(inputs, "scatter_on_surface"),
                               p.get("count", 100), p.get("seed", 0))


def _n_curve_tube(ctx, inputs, p):
    if not p.get("points"):
        raise GeometryNodeError("curve_tube needs points=[(x,y,z), ...]")
    return curve_tube_geometry(p["points"], p.get("radius", 0.1),
                               p.get("sides", 10), color=p.get("color"))


def _n_text(ctx, inputs, p):
    if not p.get("text"):
        raise GeometryNodeError("text node needs text='ASHEN'")
    return text_geometry(p["text"], p.get("size", 1.0), p.get("depth", 0.2),
                         color=p.get("color"),
                         **({"font": p["font"]} if p.get("font") else {}),
                         **({"bevel": p["bevel"]} if p.get("bevel") else {}))


def _n_decimate(ctx, inputs, p):
    return decimate_geometry(_geo_in(inputs, "decimate"),
                             p.get("cell_size", 0.1))


def _n_solidify(ctx, inputs, p):
    return solidify_geometry(_geo_in(inputs, "solidify"),
                             p.get("thickness", 0.05))


def _n_triangulate(ctx, inputs, p):
    return triangulate_geometry(_geo_in(inputs, "triangulate"))


def _n_merge_distance(ctx, inputs, p):
    return merge_by_distance_geometry(_geo_in(inputs, "merge_by_distance"),
                                      p.get("tolerance", 1e-6))


def _n_bounding_sphere(ctx, inputs, p):
    return bounding_sphere_geometry(_geo_in(inputs, "bounding_sphere"),
                                    color=p.get("color"))


_GEO_IN = {"geometry": ("geometry", True, False)}
NODE_TYPES.update({
    "mirror": ("geometry", dict(_GEO_IN), {"axis", "plane", "merge"},
               _n_mirror, "Mirror Geometry across an axis plane"),
    "radial_array": ("geometry", dict(_GEO_IN), {"count", "center", "angle"},
                     _n_radial_array, "Radial array about Z"),
    "center_geometry": ("geometry", dict(_GEO_IN), {"ground"}, _n_center,
                        "Centre bounds on origin (ground: base z=0)"),
    "scale_to_fit": ("geometry", dict(_GEO_IN), {"size", "ground"},
                     _n_scale_to_fit, "Scale largest dimension to size"),
    "torus": ("geometry", {}, {"name", "major_radius", "minor_radius",
                               "major_segments", "minor_segments",
                               "color", "material"}, _n_torus,
              "Torus primitive"),
    "grid": ("geometry", {}, {"name", "size", "resolution", "amplitude",
                              "seed", "noise_scale", "color", "material"},
             _n_grid, "Subdivided grid / noise heightfield"),
    "scatter_on_surface": ("geometry", dict(_GEO_IN), {"count", "seed"},
                           _n_scatter_surface,
                           "Distribute Points on Faces (area-weighted)"),
    "curve_tube": ("geometry", {}, {"points", "radius", "sides", "color"},
                   _n_curve_tube, "Tube along a polyline curve"),
    "text": ("geometry", {}, {"text", "size", "depth", "color", "font",
                              "bevel"}, _n_text, "Extruded 3D text"),
    "decimate": ("geometry", dict(_GEO_IN), {"cell_size"}, _n_decimate,
                 "Decimate (vertex clustering)"),
    "solidify": ("geometry", dict(_GEO_IN), {"thickness"}, _n_solidify,
                 "Solidify open surface"),
    "triangulate": ("geometry", dict(_GEO_IN), set(), _n_triangulate,
                    "Triangulate faces"),
    "merge_by_distance": ("geometry", dict(_GEO_IN), {"tolerance"},
                          _n_merge_distance, "Merge vertices by distance"),
    "bounding_sphere": ("geometry", dict(_GEO_IN), {"color"},
                        _n_bounding_sphere, "Bounding sphere proxy"),
})
_ALIASES.update({"distribute_on_faces": "scatter_on_surface",
                 "merge_distance": "merge_by_distance",
                 "centre_geometry": "center_geometry"})


def breadth_selftest():
    """Embedded proof: ops + new nodes through the graph + JSON."""
    checks = []
    def ok(name, cond):
        checks.append(name)
        if not cond:
            raise GeometryNodeError(f"breadth_selftest failed: {name}")
    g = GeometryNodes("breadth")
    cube = g.cube(size=(1, 1, 1))
    geo = g.evaluate(cube)
    ok("center_size", geometry_size(geo) == (1.0, 1.0, 1.0))
    centred = center_geometry(transform_geometry(geo, translate=(5, 0, 2)))
    ok("center", math.dist(geometry_center(centred), (0, 0, 0)) < 1e-9)
    ok("fit", abs(max(geometry_size(scale_to_fit(geo, 4.0))) - 4.0) < 1e-9)
    ok("mirror", geometry_stats(mirror_geometry(
        transform_geometry(geo, translate=(1, 0, 0))))["volume"] > 1.9)
    ok("array", len(array_geometry(geo, 3, (2, 0, 0)).realized().mesh.faces)
       == 18)
    ok("radial", geometry_stats(radial_array_geometry(
        transform_geometry(geo, translate=(3, 0, 0)), 4))["mesh_faces"] == 24)
    torus = Geometry(mesh=torus_mesh(major_radius=1, minor_radius=0.3))
    ok("torus", geometry_stats(torus)["closed"]
       and abs(geometry_stats(torus)["volume"]
               - 2 * math.pi ** 2 * 0.09) < 0.08)
    grid = Geometry(mesh=grid_mesh(size=(4, 4), resolution=(8, 8),
                                   height=("noise", 0.5, 3, 0.3)))
    ok("grid", len(grid.mesh.faces) == 64 and geometry_size(grid)[2] > 0.1)
    surf = scatter_on_geometry(geo, count=50, seed=1)
    ok("scatter_surface", len(surf.points) == 50
       and "normal" in surf.points.attributes)
    tube = curve_tube_geometry([(0, 0, 0), (2, 0, 1), (4, 0, 0)], radius=0.1)
    ok("curve_tube", len(tube.mesh.faces) > 20)
    txt = text_geometry("Hi", size=1.0, depth=0.2)
    ok("text", len(txt.mesh.faces) > 50 and geometry_stats(txt)["volume"] > 0)
    ball = Geometry(mesh=sphere_mesh("B", radius=1, segments=24, rings=16))
    ok("decimate", len(decimate_geometry(ball, 0.35).mesh.faces)
       < len(ball.mesh.faces) // 2)
    ok("solidify", geometry_stats(solidify_geometry(
        Geometry(mesh=plane_mesh("P", size=(2, 2))), 0.1))["closed"])
    ok("triangulate", all(len(f) == 3
                           for f in triangulate_geometry(geo).mesh.faces))
    ok("merge_distance", len(merge_by_distance_geometry(geo).mesh.vertices)
       == 8)
    ok("separate", len(separate_geometry(array_geometry(geo, 2, (3, 0, 0))))
       == 2)
    ok("bounding_sphere", geometry_size(bounding_sphere_geometry(geo))[0]
       > 1.7)
    # through the graph, incl. JSON round-trip of a new node type
    g2 = GeometryNodes("nodes")
    out = g2.mirror(g2.transform(g2.cube(size=(1, 1, 1)),
                                 translate=(1, 0, 0)), axis="x")
    out = g2.join(out, g2.torus(major_radius=2, minor_radius=0.2),
                  g2.text(text="A", size=0.8, depth=0.1),
                  g2.curve_tube(points=[(0, 0, 0), (3, 0, 2)], radius=0.08))
    g2.set_output(out)
    ok("graph_nodes", g2.evaluate(out).describe()["mesh_faces"] > 100)
    g3 = GeometryNodes.from_dict(json.loads(json.dumps(g2.to_dict())))
    ok("graph_json", g3.evaluate().describe()["mesh_faces"]
       == g2.evaluate(out).describe()["mesh_faces"])
    ok("node_types", {"mirror", "torus", "text", "scatter_on_surface"}
       <= set(NODE_TYPES))
    return {"module": "geometry_nodes", "checks": len(checks),
            "passed": checks, "node_types": len(NODE_TYPES)}


__all__ += ["geometry_center", "geometry_size", "center_geometry",
            "scale_to_fit", "mirror_geometry", "array_geometry",
            "radial_array_geometry", "torus_mesh", "grid_mesh",
            "scatter_on_geometry", "curve_tube_geometry", "text_geometry",
            "decimate_geometry", "solidify_geometry",
            "triangulate_geometry", "merge_by_distance_geometry",
            "separate_geometry", "bounding_sphere_geometry",
            "geometry_stats", "breadth_selftest"]
