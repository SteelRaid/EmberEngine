"""Wave16 A06: arbitrary Geometry Nodes graphs, fields and attributes.

This module is deliberately additive: importing it registers new node
types in ``geometry_nodes.NODE_TYPES`` (so the existing fluent builder,
manual add/connect and JSON round-trip all work) and provides a graph
class with lazy switches and evaluation budgets.  No existing node
changes meaning.

Easy API::

    from ashen_easy.wave16_a06_geometry_nodes import (
        Wave16GeometryNodes, field_expression)

    g = Wave16GeometryNodes("city")
    pts = g.grid_points(rows=8, cols=12, spacing=1.4)
    # arbitrary field graph from one safe expression; bare names are
    # named attributes, position/index/id/normal are built in
    height = g.field_expression(
        expression="clamp(0.4 + noise(seed=3, scale=0.35) * 2.2 "
                   "+ position.x * 0.03, 0.3, 3.0)")
    pts = g.store_attribute_filtered(
        pts, height, name="height",
        selection=g.field_expression(expression="index % 7 != 0"),
        default=0.35)
    pts = g.duplicate_elements(
        pts, domain="points", amount=2, offset=(0.18, 0.18, 0),
        selection=g.field_expression(expression="height > 1.8"))
    towers = g.instance_on_points(
        pts, g.cube(size=(0.55, 0.55, 1.0), color="teal"),
        scale_field=g.field_vector(
            z=g.field_attribute(name="height")))
    # lazy: the unchosen branch is never evaluated (Wave16 graph)
    out = g.switch_geometry(towers, g.cube(size=(1, 1, 1)),
                            switch=True)
    geo = g.evaluate(out, max_elements=200_000, max_seconds=10)
    print(g.last_stats["skipped"], g.last_stats["rss_mib_end"])

New nodes: ``field_expression``, ``store_attribute_filtered``,
``delete_elements`` (Blender selection semantics: True = deleted),
``duplicate_elements`` (per-element amount/selection fields),
``filter_attributes``, ``remove_attribute``, ``rename_attribute``,
``attribute_exists``, ``switch_geometry`` / ``switch_value`` /
``switch_vector``.  The same operations exist as plain functions:
``store_attribute_filtered``, ``delete_elements``,
``duplicate_elements``, ``filter_attributes``, ``remove_attribute``,
``rename_attribute``, ``attribute_schema``, ``has_attribute``.

Honest limits: there is no loose-edge/corner storage in IndexedMesh,
so deleting edges/corners deletes the faces using them and
duplicating edges/corners is rejected (duplicate faces instead);
attribute types are float/int/bool/vector/string; zone bodies still
evaluate through the base evaluator, so lazy-switch/budget apply to
the outer graph, not inside a repeat/simulation/foreach body.
"""
from __future__ import annotations

import ast
import copy
import fnmatch
import math
import resource
import time
from dataclasses import dataclass

from .geometry_nodes import (
    NODE_TYPES, Field, GeoInstance, Geometry, GeometryNodeError,
    GeometryNodes, attribute_field, capture_attribute, constant_field,
    domain_size, evaluate_field, id_field, index_field, math_field,
    noise_field, normal_field, position_field, random_field,
    switch_field, vector_field, zone_field,
)
from .geometry_nodes import _ALIASES, _canonical_domain, _corner_map
from .geometry_nodes import _field_values, _is_num, _is_vec, _mesh_edges
from .scatter import PointCloud
from .scene_graph import IndexedMesh

__all__ = [
    "Wave16GeometryNodes", "A06Graph", "Budget", "BudgetExceeded",
    "field_expression", "attribute_schema", "has_attribute",
    "store_attribute_filtered", "delete_elements", "duplicate_elements",
    "filter_attributes", "remove_attribute", "rename_attribute",
    "switch_geometry", "switch_value", "switch_vector", "switch_any",
    "validate_graph", "register_wave16_nodes", "cheat_sheet_wave16",
    "WAVE16_NODE_TYPES", "rss_mib", "peak_rss_mib",
]

WAVE16_NODE_TYPES = (
    "field_expression", "store_attribute_filtered", "delete_elements",
    "duplicate_elements", "filter_attributes", "remove_attribute",
    "rename_attribute", "attribute_exists", "switch_geometry",
    "switch_value", "switch_vector",
)

_MESH_DOMAIN = {"vertices": "point", "faces": "face", "corners": "corner"}
_NATIVE_DOMAINS = ("points", "instances", "vertices", "faces", "corners")


class BudgetExceeded(GeometryNodeError):
    """Evaluation exceeded a caller-declared budget (node/elements/
    seconds/RSS).  The message names the node and the limit."""


@dataclass
class Budget:
    max_nodes: int | None = None
    max_elements: int | None = None
    max_seconds: float | None = None
    max_rss_mib: float | None = None


def rss_mib():
    """Current resident set size in MiB (Linux /proc, ru_maxrss
    fallback)."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                 / 1024.0, 1)


def peak_rss_mib():
    vals = [resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0]
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    vals.append(int(line.split()[1]) / 1024.0)
    except OSError:
        pass
    return round(max(vals), 1)


def _check_geo(geo, what="geometry"):
    if not isinstance(geo, Geometry):
        raise GeometryNodeError(
            f"{what} must be a Geometry, got {geo!r}.")
    return geo


def _values(field_or_values, geo, domain, zone=None):
    """Field | attribute name | list | scalar/vector broadcast ->
    per-element list."""
    if isinstance(field_or_values, bool) or _is_num(field_or_values):
        return [field_or_values] * domain_size(geo, domain)
    if isinstance(field_or_values, tuple) and _is_vec(field_or_values) \
            and domain_size(geo, domain) != 3:
        return [tuple(field_or_values)] * domain_size(geo, domain)
    return _field_values(field_or_values, geo, domain, zone)


def _selection(selection, geo, domain, zone=None):
    if selection is None:
        return [True] * domain_size(geo, domain)
    return [bool(v) for v in _values(selection, geo, domain, zone)]


# --------------------------------------------------------------------------
# Field expressions: arbitrary field graphs from one safe expression
# --------------------------------------------------------------------------
_UNARY_FUNCS = {"abs", "sqrt", "floor", "ceil", "sin", "cos", "tan",
                "asin", "acos", "atan", "exp", "sign", "round",
                "trunc", "fraction", "radians", "degrees",
                "inverse_sqrt", "length", "normalize", "not"}
_BINARY_FUNCS = {"min", "max", "atan2", "log", "snap", "pingpong",
                 "smooth_min", "smooth_max", "dot", "cross",
                 "distance", "reflect", "project", "wrap"}


def field_expression(expression):
    """Compile a safe expression string into a ``Field``.

    Built-ins: ``position`` / ``normal`` (``.x/.y/.z``), ``index``,
    ``id``; bare names and ``attr("name")`` / ``attr.name`` read named
    attributes; ``random(seed=, min=, max=, kind=)``,
    ``noise(seed=, scale=, octaves=)``, ``zone("iteration")``,
    ``vec(x, y, z)``, ``clamp(v, lo, hi)``, ``map_range(v, ...)``,
    ``switch(cond, a, b)``, the usual math functions, ``+ - * / % **``,
    comparisons, ``and/or/not`` and ``a if cond else b``.  Anything
    else (calls to unknown names, subscripts, dunders) is rejected --
    this is a field graph, not eval().
    """
    if not isinstance(expression, str) or not expression.strip():
        raise GeometryNodeError(
            "field_expression needs a non-empty string, e.g. "
            "field_expression('position.z * 2 + index * 0.1').")
    if len(expression) > 2000:
        raise GeometryNodeError(
            f"field expression is {len(expression)} chars (max 2000). "
            "Fix: split it into named attributes / field_math nodes.")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise GeometryNodeError(
            f"bad field expression {expression!r}: {exc.msg}. "
            "Example: 'clamp(height * 2, 0, 3) if index % 2 else 0.5'."
        ) from None
    if sum(1 for _ in ast.walk(tree)) > 500:
        raise GeometryNodeError(
            "field expression has over 500 AST nodes. Fix: split it "
            "into stored attributes and combine those.")
    return _compile(tree.body)


def _const(node, what):
    if isinstance(node, ast.Constant) and (
            isinstance(node.value, (int, float, bool, str))):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_const(node.operand, what)
    raise GeometryNodeError(
        f"{what} must be a constant, got {ast.dump(node)[:60]}.")


def _kwargs(node, allowed, func):
    out = {}
    for kw in node.keywords:
        if kw.arg is None or kw.arg not in allowed:
            raise GeometryNodeError(
                f"{func}() has no argument {kw.arg!r}. "
                f"Valid: {', '.join(sorted(allowed))}.")
        out[kw.arg] = _const(kw.value, f"{func} {kw.arg}=")
    return out


def _compile(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or _is_num(node.value):
            return constant_field(node.value)
        raise GeometryNodeError(
            f"constant {node.value!r} is not a field value. "
            "Use numbers/bools, vec(x, y, z) for vectors.")
    if isinstance(node, ast.Name):
        name = node.id
        if name == "position":
            return position_field()
        if name == "normal":
            return normal_field()
        if name == "index":
            return index_field()
        if name == "id":
            return id_field()
        if name.startswith("_"):
            raise GeometryNodeError(
                f"name {name!r} is not allowed in a field expression.")
        return attribute_field(name)      # bare name = named attribute
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and \
                node.value.id in ("attr", "attribute"):
            return attribute_field(node.attr)
        base = _compile(node.value)
        if node.attr in ("x", "y", "z"):
            return base.component(node.attr)
        raise GeometryNodeError(
            f".{node.attr} is not a field component. Use .x/.y/.z, "
            "or attr.name for a named attribute.")
    if isinstance(node, (ast.Tuple, ast.List)):
        if len(node.elts) != 3:
            raise GeometryNodeError(
                "a vector literal needs 3 components: vec(x, y, z).")
        return vector_field(*[_compile(e) for e in node.elts])
    if isinstance(node, ast.BinOp):
        ops = {ast.Add: "add", ast.Sub: "subtract",
               ast.Mult: "multiply", ast.Div: "divide",
               ast.Mod: "modulo", ast.Pow: "power"}
        op = ops.get(type(node.op))
        if op is None:
            raise GeometryNodeError(
                f"operator {type(node.op).__name__} is not a field "
                "operation. Use + - * / % **.")
        return math_field(op, _compile(node.left), _compile(node.right))
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            return -_compile(node.operand)
        if isinstance(node.op, ast.UAdd):
            return _compile(node.operand)
        if isinstance(node.op, ast.Not):
            return math_field("not", _compile(node.operand))
        raise GeometryNodeError("only -, + and not are unary field ops.")
    if isinstance(node, ast.BoolOp):
        op = "and" if isinstance(node.op, ast.And) else "or"
        out = _compile(node.values[0])
        for value in node.values[1:]:
            out = math_field(op, out, _compile(value))
        return out
    if isinstance(node, ast.Compare):
        ops = {ast.Gt: "greater", ast.Lt: "less",
               ast.GtE: "greater_equal", ast.LtE: "less_equal",
               ast.Eq: "equal", ast.NotEq: "not_equal"}
        left, out = _compile(node.left), None
        for op_node, comparator in zip(node.ops, node.comparators):
            op = ops.get(type(op_node))
            if op is None:
                raise GeometryNodeError(
                    "field comparisons are > < >= <= == !=.")
            right = _compile(comparator)
            term = math_field(op, left, right)
            out = term if out is None else math_field("and", out, term)
            left = right
        return out
    if isinstance(node, ast.IfExp):
        return switch_field(_compile(node.test), _compile(node.body),
                            _compile(node.orelse))
    if isinstance(node, ast.Call):
        return _compile_call(node)
    raise GeometryNodeError(
        f"{type(node).__name__} is not allowed in a field expression. "
        "Use arithmetic, comparisons, attr('name'), vec(), clamp(), "
        "noise(), random(), switch() and math functions.")


def _compile_call(node):
    if not isinstance(node.func, ast.Name):
        raise GeometryNodeError(
            "only plain function calls are allowed in field "
            "expressions, e.g. clamp(height, 0, 2).")
    func = node.func.id
    args = node.args
    if func in ("attr", "attribute"):
        if not 1 <= len(args) <= 2:
            raise GeometryNodeError(
                "attr('name') or attr('name', default).")
        name = _const(args[0], "attr name")
        default = _const(args[1], "attr default") if len(args) == 2 \
            else None
        kw = _kwargs(node, {"default"}, func)
        return attribute_field(str(name),
                               default=kw.get("default", default))
    if func == "random":
        kw = _kwargs(node, {"seed", "min", "max", "kind", "probability"},
                     func)
        if args:
            raise GeometryNodeError(
                "random(seed=3, min=0.7, max=1.5, kind='float').")
        return random_field(**kw)
    if func == "noise":
        kw = _kwargs(node, {"seed", "scale", "octaves"}, func)
        if args:
            raise GeometryNodeError("noise(seed=3, scale=0.35).")
        return noise_field(**kw)
    if func == "zone":
        if len(args) != 1:
            raise GeometryNodeError("zone('iteration').")
        kw = _kwargs(node, {"default"}, func)
        return zone_field(str(_const(args[0], "zone name")), **kw)
    if func in ("vec", "vector"):
        if len(args) != 3 or node.keywords:
            raise GeometryNodeError("vec(x, y, z) with 3 components.")
        return vector_field(*[_compile(a) for a in args])
    if func == "clamp":
        if len(args) != 3:
            raise GeometryNodeError("clamp(value, lo, hi).")
        value, lo, hi = (_compile(a) for a in args)
        return math_field("min", math_field("max", value, lo), hi)
    if func == "switch":
        if len(args) != 3:
            raise GeometryNodeError("switch(condition, true, false).")
        return switch_field(*[_compile(a) for a in args])
    if func == "map_range":
        if not 1 <= len(args) <= 5:
            raise GeometryNodeError(
                "map_range(value, from_min, from_max, to_min, to_max).")
        names = ["from_min", "from_max", "to_min", "to_max"]
        params = {names[i]: float(_const(a, "map_range bound"))
                  for i, a in enumerate(args[1:])}
        extra = _kwargs(node, set(names) | {"clamp", "smooth"}, func)
        params.update({k: float(v) for k, v in extra.items()
                       if k in names})
        return _compile(args[0]).map_range(
            clamp=bool(extra.get("clamp", True)),
            smooth=bool(extra.get("smooth", False)), **params)
    if func == "component":
        if len(args) != 2:
            raise GeometryNodeError("component(vector, 'z').")
        return _compile(args[0]).component(
            str(_const(args[1], "component axis")))
    if func in _UNARY_FUNCS:
        if len(args) != 1 or node.keywords:
            raise GeometryNodeError(f"{func}(value) takes one argument.")
        return math_field(func, _compile(args[0]))
    if func in _BINARY_FUNCS:
        if len(args) != 2 or node.keywords:
            raise GeometryNodeError(f"{func}(a, b) takes two arguments.")
        return math_field(func, _compile(args[0]), _compile(args[1]))
    raise GeometryNodeError(
        f"unknown field function {func!r}. Valid: attr, random, "
        "noise, zone, vec, clamp, switch, map_range, component, "
        + ", ".join(sorted(_UNARY_FUNCS | _BINARY_FUNCS)) + ".")


# --------------------------------------------------------------------------
# Attributes: schema / store-with-selection / filter / remove / rename
# --------------------------------------------------------------------------
def _type_of(values):
    kinds = set()
    for value in values:
        if value is None:
            continue
        if isinstance(value, bool):
            kinds.add("bool")
        elif isinstance(value, int):
            kinds.add("int")
        elif isinstance(value, float):
            kinds.add("float")
        elif _is_vec(value):
            kinds.add("vector")
        elif isinstance(value, str):
            kinds.add("string")
        else:
            kinds.add(type(value).__name__)
    if not kinds:
        return "empty"
    if kinds == {"int", "float"}:
        return "float"
    return kinds.pop() if len(kinds) == 1 else "mixed"


def _native_attrs(geo, domain):
    """Live dict of native attributes for one domain (instances are
    per-instance dicts; handled by callers)."""
    if domain == "points":
        return geo.points.attributes if geo.points else {}
    if domain in _MESH_DOMAIN:
        return geo.mesh.attributes[_MESH_DOMAIN[domain]] if geo.mesh \
            else {}
    return {}


def attribute_schema(geo):
    """-> {domain: {name: {"type", "count"}}} for native attributes
    on points/instances/vertices/faces/corners (no interpolation)."""
    _check_geo(geo)
    out = {}
    for domain in _NATIVE_DOMAINS:
        if domain == "instances":
            names = sorted({k for i in geo.instances
                            for k in i.attributes})
            out[domain] = {name: {
                "type": _type_of([i.attributes.get(name)
                                  for i in geo.instances]),
                "count": len(geo.instances)} for name in names}
        else:
            out[domain] = {name: {"type": _type_of(values),
                                  "count": len(values)}
                           for name, values in
                           sorted(_native_attrs(geo, domain).items())}
    return out


def has_attribute(geo, name, domain=None):
    """True when ``name`` exists natively (on ``domain`` if given)."""
    schema = attribute_schema(geo)
    if domain is not None:
        domain = _canonical_domain(geo, domain)
        return name in schema.get(domain, {})
    return any(name in attrs for attrs in schema.values())


def _coerce(value, data_type, name):
    if data_type == "auto":
        return tuple(value) if _is_vec(value) else value
    try:
        if data_type == "float":
            return float(value)
        if data_type == "int":
            return int(value)
        if data_type == "bool":
            return bool(value)
        if data_type == "string":
            return str(value)
        if data_type == "vector":
            if _is_vec(value):
                return tuple(float(v) for v in value)
            return (float(value),) * 3
    except (TypeError, ValueError):
        raise GeometryNodeError(
            f"attribute {name!r}: value {value!r} is not a "
            f"{data_type}.") from None
    raise GeometryNodeError(
        f"data_type must be auto/float/int/bool/vector/string, got "
        f"{data_type!r}.")


def _existing_values(geo, name, domain):
    if domain == "instances":
        if geo.instances and any(name in i.attributes
                                 for i in geo.instances):
            return [i.attributes.get(name) for i in geo.instances]
        return None
    values = _native_attrs(geo, domain).get(name)
    return list(values) if values is not None else None


def store_attribute_filtered(geo, field_or_values, name, domain="points",
                             selection=None, data_type="auto",
                             default=None, zone=None):
    """Store Named Attribute with a Selection input (Blender): only
    selected elements get the new field value; unselected elements
    keep their existing value, or ``default`` (zero of the stored
    type when omitted) for a new attribute.  ``data_type`` coerces
    float/int/bool/vector/string.  Returns a new Geometry."""
    _check_geo(geo)
    if not name or not isinstance(name, str):
        raise GeometryNodeError(
            "store_attribute_filtered needs name='height'.")
    domain = _canonical_domain(geo, domain)
    if domain == "edges":
        raise GeometryNodeError(
            "store on edges: IndexedMesh has no edge attribute "
            "storage. Fix: domain='corners' or 'vertices'.")
    if domain_size(geo, domain) == 0:
        raise GeometryNodeError(
            f"store_attribute_filtered domain={domain!r}: geometry "
            "has no such elements.")
    values = _values(field_or_values, geo, domain, zone)
    keep = _selection(selection, geo, domain, zone)
    existing = _existing_values(geo, name, domain)
    if default is None:
        sample = next((v for v, k in zip(values, keep) if k), 0.0)
        default = (0.0, 0.0, 0.0) if _is_vec(sample) else \
            False if isinstance(sample, bool) else 0.0
    merged = []
    for i, (value, selected) in enumerate(zip(values, keep)):
        if selected:
            merged.append(_coerce(value, data_type, name))
        elif existing is not None and existing[i] is not None:
            merged.append(_coerce(existing[i], data_type, name)
                          if data_type != "auto" else existing[i])
        else:
            merged.append(_coerce(default, data_type, name))
    return capture_attribute(geo, merged, name, domain=domain)


def _patterns(value, what):
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    try:
        return [str(v) for v in value]
    except TypeError:
        raise GeometryNodeError(
            f"{what} must be a name/pattern or list of them, got "
            f"{value!r}.") from None


def filter_attributes(geo, keep=None, remove=None, domains=None):
    """Keep/remove attributes by name or fnmatch pattern
    (``keep=['height', 'uv_*']``, ``remove='tmp_*'``), optionally
    restricted to ``domains``.  Returns a new Geometry; the input is
    not mutated."""
    _check_geo(geo)
    keep_p, remove_p = _patterns(keep, "keep"), _patterns(remove,
                                                          "remove")
    if keep_p is None and remove_p is None:
        raise GeometryNodeError(
            "filter_attributes needs keep= and/or remove= patterns, "
            "e.g. filter_attributes(geo, remove='tmp_*').")
    wanted = set(_NATIVE_DOMAINS if domains is None else
                 [_canonical_domain(geo, d) for d in
                  ([domains] if isinstance(domains, str) else domains)])

    def survives(name):
        if keep_p is not None and not any(
                fnmatch.fnmatchcase(name, p) for p in keep_p):
            return False
        return not (remove_p and any(
            fnmatch.fnmatchcase(name, p) for p in remove_p))

    out = geo.copy()
    if "points" in wanted and out.points is not None:
        out.points.attributes = {
            k: v for k, v in out.points.attributes.items()
            if survives(k)}
    if "instances" in wanted:
        for inst in out.instances:
            inst.attributes = {k: v for k, v in inst.attributes.items()
                               if survives(k)}
    if out.mesh is not None:
        for domain, mesh_domain in _MESH_DOMAIN.items():
            if domain in wanted:
                out.mesh.attributes[mesh_domain] = {
                    k: v for k, v in
                    out.mesh.attributes[mesh_domain].items()
                    if survives(k)}
    return out


def _attr_locations(geo, name, domain):
    schema = attribute_schema(geo)
    if domain is not None:
        domain = _canonical_domain(geo, domain)
        return [domain] if name in schema.get(domain, {}) else []
    return [d for d in _NATIVE_DOMAINS if name in schema[d]]


def remove_attribute(geo, name, domain=None, missing="error"):
    """Remove Named Attribute (all domains, or one).  ``missing``
    is 'error' (default) or 'ignore'."""
    _check_geo(geo)
    if missing not in ("error", "ignore"):
        raise GeometryNodeError("missing must be 'error' or 'ignore'.")
    locations = _attr_locations(geo, name, domain)
    if not locations:
        if missing == "ignore":
            return geo.copy()
        raise GeometryNodeError(
            f"no attribute {name!r}"
            + (f" on domain {domain!r}" if domain else "")
            + f". Available: {attribute_schema(geo)}.")
    out = geo.copy()
    for loc in locations:
        if loc == "points":
            out.points.attributes.pop(name, None)
        elif loc == "instances":
            for inst in out.instances:
                inst.attributes.pop(name, None)
        else:
            out.mesh.attributes[_MESH_DOMAIN[loc]].pop(name, None)
    return out


def rename_attribute(geo, old_name, new_name, domain=None):
    """Rename a named attribute (all domains, or one).  Refuses to
    overwrite an existing attribute."""
    _check_geo(geo)
    if not new_name:
        raise GeometryNodeError("rename_attribute needs a new name.")
    locations = _attr_locations(geo, old_name, domain)
    if not locations:
        raise GeometryNodeError(
            f"no attribute {old_name!r} to rename. "
            f"Available: {attribute_schema(geo)}.")
    clash = _attr_locations(geo, new_name, domain)
    if clash:
        raise GeometryNodeError(
            f"attribute {new_name!r} already exists on {clash}. "
            "Fix: remove_attribute it first.")
    out = geo.copy()
    for loc in locations:
        if loc == "points":
            out.points.attributes[new_name] = \
                out.points.attributes.pop(old_name)
        elif loc == "instances":
            for inst in out.instances:
                if old_name in inst.attributes:
                    inst.attributes[new_name] = \
                        inst.attributes.pop(old_name)
        else:
            attrs = out.mesh.attributes[_MESH_DOMAIN[loc]]
            attrs[new_name] = attrs.pop(old_name)
    return out


# --------------------------------------------------------------------------
# Delete / duplicate elements (Blender selection semantics)
# --------------------------------------------------------------------------
def _rebuild_mesh(mesh, keep_faces, keep_vertices=None):
    """Mesh with only ``keep_faces`` (vertex compaction optional);
    UV layers and point/face/corner attributes follow.  Returns
    None when no faces remain (empty geometry, not an error)."""
    if not keep_faces:
        return None
    if keep_vertices is None:
        keep_vertices = list(range(len(mesh.vertices)))
    remap = {vi: n for n, vi in enumerate(keep_vertices)}
    corners = _corner_map(mesh)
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
    uvs = {layer: [values[ci] for ci in corner_keep]
           for layer, values in mesh.uv_layers.items()}
    return IndexedMesh(
        mesh.name, [mesh.vertices[vi] for vi in keep_vertices],
        [tuple(remap[vi] for vi in mesh.faces[fi]) for fi in keep_faces],
        uv_layers=uvs or None,
        face_materials=[mesh.face_materials[fi] for fi in keep_faces],
        material_slots=[s.copy() for s in mesh.material_slots],
        attributes=attrs)


def delete_elements(geo, selection, domain="points", invert=False,
                    mode="all", zone=None):
    """Delete Geometry, Blender semantics: elements where the
    selection field is True are deleted (the older ``delete`` node
    keeps True instead).  Domains: points, instances, faces,
    vertices, edges, corners.  ``mode``: 'all' also compacts
    vertices; 'only_faces' / 'only_edges_faces' keep vertices.
    Edges/corners delete the faces using them (no loose-edge
    storage).  Deleting everything yields empty geometry."""
    _check_geo(geo)
    domain = _canonical_domain(geo, domain)
    if mode not in ("all", "only_faces", "only_edges_faces"):
        raise GeometryNodeError(
            f"delete mode must be all/only_faces/only_edges_faces, "
            f"got {mode!r}.")
    if domain_size(geo, domain) == 0:
        raise GeometryNodeError(
            f"delete_elements domain={domain!r}: geometry has no "
            "such elements.")
    selected = _selection(selection, geo, domain, zone)
    if invert:
        selected = [not s for s in selected]
    out = geo.copy()
    if domain == "points":
        out.points = out.points.filter(
            lambda pos, i, attrs: not selected[i])
        return out
    if domain == "instances":
        out.instances = [inst for inst, s in
                         zip(out.instances, selected) if not s]
        return out
    mesh = out.mesh
    if domain == "faces":
        keep_faces = [fi for fi, s in enumerate(selected) if not s]
        keep_vertices = None
    elif domain == "vertices":
        if mode == "all":
            keep_vertices = [vi for vi, s in enumerate(selected)
                             if not s]
            keep_set = set(keep_vertices)
            keep_faces = [fi for fi, f in enumerate(mesh.faces)
                          if all(vi in keep_set for vi in f)]
        else:
            keep_vertices = None
            keep_faces = [fi for fi, f in enumerate(mesh.faces)
                          if not any(selected[vi] for vi in f)]
    elif domain == "edges":
        edges = _mesh_edges(mesh)
        bad = {edges[ei] for ei, s in enumerate(selected) if s}
        keep_vertices = None
        keep_faces = []
        for fi, face in enumerate(mesh.faces):
            face_edges = {tuple(sorted((face[k],
                                         face[(k + 1) % len(face)])))
                          for k in range(len(face))}
            if not face_edges & bad:
                keep_faces.append(fi)
    else:                                    # corners
        corners = _corner_map(mesh)
        bad_faces = {corners[ci][0] for ci, s in enumerate(selected)
                     if s}
        keep_vertices = None
        keep_faces = [fi for fi in range(len(mesh.faces))
                      if fi not in bad_faces]
    out.mesh = _rebuild_mesh(mesh, keep_faces, keep_vertices)
    return out


def _amounts(amount, geo, domain, selected, zone):
    if isinstance(amount, (Field, dict, str, list, tuple)):
        raw = _values(amount, geo, domain, zone)
    else:
        raw = [amount] * domain_size(geo, domain)
    out = []
    for i, value in enumerate(raw):
        if isinstance(value, bool) or not _is_num(value):
            raise GeometryNodeError(
                f"duplicate amount for element {i} must be a whole "
                f"number >= 0, got {value!r}.")
        count = int(value)
        if count != value or count < 0:
            raise GeometryNodeError(
                f"duplicate amount for element {i} must be a whole "
                f"number >= 0, got {value!r}.")
        out.append(count if selected[i] else 1)
    return out


def duplicate_elements(geo, domain="points", amount=2, selection=None,
                       offset=(0.0, 0.0, 0.0),
                       index_name="duplicate_index",
                       source_name="duplicate_source",
                       max_output=2_000_000, zone=None):
    """Duplicate Elements: each selected element appears ``amount``
    times in total (amount=1 is identity, 0 deletes it); unselected
    elements appear once.  ``amount`` and ``selection`` may be
    fields/lists.  Copy ``k`` is shifted by ``offset * k`` and gets
    ``duplicate_index=k`` / ``duplicate_source=<original index>``
    attributes (pass None to skip).  Domains: points, instances,
    faces, vertices.  ``max_output`` is a pre-allocation budget."""
    _check_geo(geo)
    domain = _canonical_domain(geo, domain)
    if domain in ("edges", "corners"):
        raise GeometryNodeError(
            f"duplicate domain={domain!r} has no storage here. "
            "Fix: duplicate domain='faces' (copies carry their "
            "corners) or 'vertices'.")
    if domain_size(geo, domain) == 0:
        raise GeometryNodeError(
            f"duplicate_elements domain={domain!r}: geometry has no "
            "such elements.")
    offset = tuple(float(v) for v in offset) \
        if isinstance(offset, (list, tuple)) and len(offset) == 3 \
        else None
    if offset is None or not all(math.isfinite(v) for v in offset):
        raise GeometryNodeError(
            f"duplicate offset must be (x, y, z), got {offset!r}.")
    selected = _selection(selection, geo, domain, zone)
    counts = _amounts(amount, geo, domain, selected, zone)
    total = sum(counts)
    if total > max_output:
        raise BudgetExceeded(
            f"duplicate_elements would produce {total} {domain} "
            f"(max_output={max_output}). Fix: lower amount/selection "
            "or raise max_output deliberately.")
    out = geo.copy()
    if domain == "points":
        positions, attrs = [], {k: [] for k in out.points.attributes}
        index_vals, source_vals = [], []
        for i, count in enumerate(counts):
            for k in range(count):
                x, y, z = out.points.positions[i]
                positions.append((x + offset[0] * k,
                                  y + offset[1] * k,
                                  z + offset[2] * k))
                for name in attrs:
                    attrs[name].append(out.points.attributes[name][i])
                index_vals.append(k)
                source_vals.append(i)
        if index_name:
            attrs[index_name] = index_vals
        if source_name:
            attrs[source_name] = source_vals
        out.points = PointCloud(positions, attrs, seed=out.points.seed)
        return out
    if domain == "instances":
        instances = []
        for i, count in enumerate(counts):
            inst = out.instances[i]
            for k in range(count):
                matrix = [list(row) for row in inst.matrix]
                for axis in range(3):
                    matrix[axis][3] += offset[axis] * k
                attrs = dict(inst.attributes)
                if index_name:
                    attrs[index_name] = k
                if source_name:
                    attrs[source_name] = i
                instances.append(GeoInstance(
                    inst.mesh,
                    tuple(tuple(row) for row in matrix), attrs))
        out.instances = instances
        return out
    mesh = out.mesh
    if domain == "vertices":
        vertices = list(mesh.vertices)
        point_attrs = {k: list(v)
                       for k, v in mesh.attributes["point"].items()}
        index_vals = [0] * len(vertices)
        source_vals = list(range(len(vertices)))
        for i, count in enumerate(counts):
            for k in range(1, count):       # copy 0 is the original
                x, y, z = mesh.vertices[i]
                vertices.append((x + offset[0] * k,
                                 y + offset[1] * k,
                                 z + offset[2] * k))
                for name in list(point_attrs):
                    if name in (index_name, source_name):
                        continue
                    point_attrs[name].append(
                        mesh.attributes["point"][name][i])
                index_vals.append(k)
                source_vals.append(i)
        if index_name:
            point_attrs[index_name] = index_vals
        if source_name:
            point_attrs[source_name] = source_vals
        out.mesh = IndexedMesh(
            mesh.name, vertices, list(mesh.faces),
            uv_layers={k: list(v) for k, v in mesh.uv_layers.items()},
            face_materials=list(mesh.face_materials),
            material_slots=[s.copy() for s in mesh.material_slots],
            attributes={"point": point_attrs,
                        "face": copy.deepcopy(mesh.attributes["face"]),
                        "corner": copy.deepcopy(
                            mesh.attributes["corner"])})
        return out
    # faces: copy 0 keeps original vertices; extra copies get fresh
    # offset vertices so faces are independent elements.
    vertices = list(mesh.vertices)
    point_attrs = {k: list(v)
                   for k, v in mesh.attributes["point"].items()}
    faces, face_materials = [], []
    face_attrs = {k: [] for k in mesh.attributes["face"]}
    corner_attrs = {k: [] for k in mesh.attributes["corner"]}
    uvs = {layer: [] for layer in mesh.uv_layers}
    corners = _corner_map(mesh)
    corner_start = {}
    for ci, (fi, _vi) in enumerate(corners):
        corner_start.setdefault(fi, ci)
    index_vals, source_vals = [], []
    for fi, count in enumerate(counts):
        face = mesh.faces[fi]
        start = corner_start[fi]
        for k in range(count):
            if k == 0:
                faces.append(face)
            else:
                new_face = []
                for vi in face:
                    x, y, z = mesh.vertices[vi]
                    new_face.append(len(vertices))
                    vertices.append((x + offset[0] * k,
                                     y + offset[1] * k,
                                     z + offset[2] * k))
                    for name in point_attrs:
                        point_attrs[name].append(
                            mesh.attributes["point"][name][vi])
                faces.append(tuple(new_face))
            face_materials.append(mesh.face_materials[fi])
            for name in face_attrs:
                face_attrs[name].append(mesh.attributes["face"][name][fi])
            for name in corner_attrs:
                corner_attrs[name].extend(
                    mesh.attributes["corner"][name]
                    [start:start + len(face)])
            for layer in uvs:
                uvs[layer].extend(
                    mesh.uv_layers[layer][start:start + len(face)])
            index_vals.append(k)
            source_vals.append(fi)
    if not faces:
        out.mesh = None
        return out
    if index_name:
        face_attrs[index_name] = index_vals
    if source_name:
        face_attrs[source_name] = source_vals
    out.mesh = IndexedMesh(
        mesh.name, vertices, faces, uv_layers=uvs or None,
        face_materials=face_materials,
        material_slots=[s.copy() for s in mesh.material_slots],
        attributes={"point": point_attrs, "face": face_attrs,
                    "corner": corner_attrs})
    return out


# --------------------------------------------------------------------------
# Switch (typed, plain-function form)
# --------------------------------------------------------------------------
def switch_geometry(flag, true_geo, false_geo):
    return _check_geo(true_geo if flag else false_geo,
                      "switch branch").copy()


def switch_value(flag, true_value, false_value):
    value = true_value if flag else false_value
    if isinstance(value, bool) or not _is_num(value):
        raise GeometryNodeError(
            f"switch_value branches must be numbers, got {value!r}.")
    return float(value)


def switch_vector(flag, true_value, false_value):
    value = true_value if flag else false_value
    if not _is_vec(value):
        raise GeometryNodeError(
            f"switch_vector branches must be (x, y, z), got {value!r}.")
    return tuple(float(v) for v in value)


def switch_any(flag, true_value, false_value):
    """Pick by type: Geometry / number / vector / Field branches
    (both branches must be the same kind)."""
    def kind(v):
        return ("geometry" if isinstance(v, Geometry) else
                "field" if isinstance(v, Field) else
                "vector" if _is_vec(v) else
                "value" if _is_num(v) or isinstance(v, bool) else
                type(v).__name__)
    if kind(true_value) != kind(false_value):
        raise GeometryNodeError(
            f"switch branches differ: {kind(true_value)} vs "
            f"{kind(false_value)}. Fix: switch same-typed values.")
    picked = true_value if flag else false_value
    return picked.copy() if isinstance(picked, Geometry) else picked


# --------------------------------------------------------------------------
# Node registration (additive; existing nodes keep their meaning)
# --------------------------------------------------------------------------
def _field_socket(inputs, socket, node):
    field = inputs.get(socket)
    if field is not None and not isinstance(field, Field):
        raise GeometryNodeError(
            f"{node} '{socket}' socket needs a field.")
    return field


def _n_field_expression(ctx, inputs, p):
    return field_expression(p.get("expression", ""))


def _n_store_filtered(ctx, inputs, p):
    geo = _check_geo(inputs["geometry"], "store_attribute_filtered")
    domain = p.get("domain", "points")
    if "field" in inputs:
        values = _field_socket(inputs, "field",
                               "store_attribute_filtered")
    elif "value" in p:
        values = p["value"]
    else:
        raise GeometryNodeError(
            "store_attribute_filtered needs a field socket or "
            "value=. Example: store_attribute_filtered(pts, "
            "g.field_expression(expression='index * 0.5'), "
            "name='height').")
    return store_attribute_filtered(
        geo, values, p.get("name"), domain=domain,
        selection=_field_socket(inputs, "selection",
                                "store_attribute_filtered"),
        data_type=p.get("data_type", "auto"),
        default=p.get("default"), zone=ctx.get("zone"))


def _selection_input(ctx, inputs, p, geo, domain, node):
    field = _field_socket(inputs, "selection", node)
    if field is not None:
        return field
    if p.get("attribute"):
        return attribute_field(p["attribute"])
    return None


def _n_delete_elements(ctx, inputs, p):
    geo = _check_geo(inputs["geometry"], "delete_elements")
    domain = p.get("domain", "points")
    selection = _selection_input(ctx, inputs, p, geo, domain,
                                 "delete_elements")
    if selection is None:
        raise GeometryNodeError(
            "delete_elements needs a selection field or "
            "attribute='name' (True = deleted). Example: "
            "delete_elements(pts, g.field_expression("
            "expression='index % 2 == 0')).")
    return delete_elements(geo, selection, domain=domain,
                           invert=bool(p.get("invert", False)),
                           mode=p.get("mode", "all"),
                           zone=ctx.get("zone"))


def _n_duplicate_elements(ctx, inputs, p):
    geo = _check_geo(inputs["geometry"], "duplicate_elements")
    domain = p.get("domain", "points")
    amount = _field_socket(inputs, "amount", "duplicate_elements")
    return duplicate_elements(
        geo, domain=domain,
        amount=amount if amount is not None else p.get("amount", 2),
        selection=_selection_input(ctx, inputs, p, geo, domain,
                                   "duplicate_elements"),
        offset=tuple(p.get("offset", (0.0, 0.0, 0.0))),
        index_name=p.get("index_name", "duplicate_index"),
        source_name=p.get("source_name", "duplicate_source"),
        max_output=p.get("max_output", 2_000_000),
        zone=ctx.get("zone"))


def _n_switch_geometry(ctx, inputs, p):
    flag = inputs.get("switch", p.get("switch", True))
    return switch_geometry(flag, inputs["true"], inputs["false"])


def _n_switch_value(ctx, inputs, p):
    flag = inputs.get("switch", p.get("switch", True))
    return switch_value(
        flag, inputs.get("true", p.get("true_value", 1.0)),
        inputs.get("false", p.get("false_value", 0.0)))


def _n_switch_vector(ctx, inputs, p):
    flag = inputs.get("switch", p.get("switch", True))
    return switch_vector(
        flag, inputs.get("true", p.get("true_value", (0, 0, 1))),
        inputs.get("false", p.get("false_value", (0, 0, 0))))


def register_wave16_nodes():
    """Register the wave16 node types (idempotent).  Called on
    import; graphs using them JSON round-trip in any process that
    imports this module first."""
    nodes = {
        "field_expression": (
            "field", {}, {"expression"}, _n_field_expression,
            "arbitrary field graph from a safe expression string"),
        "store_attribute_filtered": (
            "geometry",
            {"geometry": ("geometry", True, False),
             "field": ("field", False, False),
             "selection": ("field", False, False)},
            {"name", "domain", "data_type", "default", "value"},
            _n_store_filtered,
            "Store Named Attribute with Selection + data_type"),
        "delete_elements": (
            "geometry",
            {"geometry": ("geometry", True, False),
             "selection": ("field", False, False)},
            {"domain", "invert", "mode", "attribute"},
            _n_delete_elements,
            "Delete Geometry: selection True = deleted"),
        "duplicate_elements": (
            "geometry",
            {"geometry": ("geometry", True, False),
             "selection": ("field", False, False),
             "amount": ("field", False, False)},
            {"domain", "amount", "offset", "attribute", "index_name",
             "source_name", "max_output"},
            _n_duplicate_elements,
            "Duplicate Elements: per-element amount/selection"),
        "filter_attributes": (
            "geometry", {"geometry": ("geometry", True, False)},
            {"keep", "remove", "domains"},
            lambda c, i, p: filter_attributes(
                _check_geo(i["geometry"]), keep=p.get("keep"),
                remove=p.get("remove"), domains=p.get("domains")),
            "keep/remove attributes by name/pattern"),
        "remove_attribute": (
            "geometry", {"geometry": ("geometry", True, False)},
            {"name", "domain", "missing"},
            lambda c, i, p: remove_attribute(
                _check_geo(i["geometry"]), p.get("name"),
                domain=p.get("domain"),
                missing=p.get("missing", "error")),
            "Remove Named Attribute"),
        "rename_attribute": (
            "geometry", {"geometry": ("geometry", True, False)},
            {"old_name", "new_name", "domain"},
            lambda c, i, p: rename_attribute(
                _check_geo(i["geometry"]), p.get("old_name"),
                p.get("new_name"), domain=p.get("domain")),
            "rename a named attribute"),
        "attribute_exists": (
            "value", {"geometry": ("geometry", True, False)},
            {"name", "domain"},
            lambda c, i, p: 1.0 if has_attribute(
                _check_geo(i["geometry"]), p.get("name"),
                domain=p.get("domain")) else 0.0,
            "1.0 when the named attribute exists (switch input)"),
        "switch_geometry": (
            "geometry",
            {"true": ("geometry", True, False),
             "false": ("geometry", True, False),
             "switch": ("value", False, False)},
            {"switch"}, _n_switch_geometry,
            "Switch geometry (lazy in Wave16GeometryNodes)"),
        "switch_value": (
            "value",
            {"true": ("value", False, False),
             "false": ("value", False, False),
             "switch": ("value", False, False)},
            {"switch", "true_value", "false_value"}, _n_switch_value,
            "Switch number (lazy in Wave16GeometryNodes)"),
        "switch_vector": (
            "vector",
            {"true": ("vector", False, False),
             "false": ("vector", False, False),
             "switch": ("value", False, False)},
            {"switch", "true_value", "false_value"}, _n_switch_vector,
            "Switch vector (lazy in Wave16GeometryNodes)"),
    }
    for name, spec in nodes.items():
        NODE_TYPES.setdefault(name, spec)
    _ALIASES.setdefault("field_from_expression", "field_expression")
    _ALIASES.setdefault("store_named_attribute_filtered",
                        "store_attribute_filtered")
    _ALIASES.setdefault("duplicate_element", "duplicate_elements")
    _ALIASES.setdefault("remove_named_attribute", "remove_attribute")
    return sorted(nodes)


register_wave16_nodes()


# --------------------------------------------------------------------------
# Graph: lazy switch + budget + validation
# --------------------------------------------------------------------------
_LAZY_SWITCHES = {"switch", "switch_geometry", "switch_value",
                  "switch_vector"}


def _element_count(value):
    if not isinstance(value, Geometry):
        return 0
    return sum(domain_size(value, d) for d in
               ("points", "instances", "vertices", "faces"))


def validate_graph(graph, output=None):
    """Static check without evaluating: required sockets, cycles,
    reachable/unreachable nodes from the output.  Returns a report
    dict; raises GeometryNodeError on a cycle/missing input."""
    if output is not None:
        out_id = graph._id_of(output, "output")
    elif graph.output is not None:
        out_id = graph.output
    else:
        used = {l["from"] for l in graph.links}
        sinks = [n for n in graph.nodes if n not in used]
        if len(sinks) != 1:
            raise GeometryNodeError(
                f"validate needs an output: {len(sinks)} unconnected "
                f"outputs {sinks}.")
        out_id = sinks[0]
    reachable, stack, state = [], [], {}

    def visit(node_id):
        mark = state.get(node_id)
        if mark == "done":
            return
        if mark == "open":
            cycle = stack[stack.index(node_id):] + [node_id]
            raise GeometryNodeError(
                f"node graph cycle: {' -> '.join(cycle)}.")
        state[node_id] = "open"
        stack.append(node_id)
        node = graph.nodes[node_id]
        _out, sockets, _params, _fn, _doc = NODE_TYPES[node["type"]]
        for socket, (_type, required, _multi) in sockets.items():
            sources = [l["from"] for l in graph.links
                       if l["to"] == node_id and l["socket"] == socket]
            if required and not sources:
                raise GeometryNodeError(
                    f"node '{node_id}' ({node['type']}) input "
                    f"'{socket}' is not connected.")
            for source in sources:
                visit(source)
        stack.pop()
        state[node_id] = "done"
        reachable.append(node_id)

    visit(out_id)
    return {"output": out_id, "nodes": len(graph.nodes),
            "links": len(graph.links),
            "reachable": reachable,
            "unreachable": sorted(set(graph.nodes) - set(reachable)),
            "types": sorted({v["type"] for v in graph.nodes.values()}),
            "ok": True}


class Wave16GeometryNodes(GeometryNodes):
    """GeometryNodes + lazy switches + evaluation budget.

    ``evaluate(out, max_nodes=..., max_elements=...,
    max_seconds=..., max_rss_mib=...)`` (or ``budget=Budget(...)``).
    Switch nodes (including the base ``switch``) evaluate only the
    chosen branch; skipped branch roots land in
    ``last_stats['skipped']``.  ``last_stats`` also gains per-node
    seconds, element counts, elapsed and RSS start/end/peak.
    """

    def validate(self, output=None):
        return validate_graph(self, output)

    def evaluate(self, output=None, inputs=None, _zone=None,
                 budget=None, max_nodes=None, max_elements=None,
                 max_seconds=None, max_rss_mib=None):
        if budget is None:
            budget = Budget(max_nodes, max_elements, max_seconds,
                            max_rss_mib)
        elif isinstance(budget, dict):
            budget = Budget(**budget)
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
        ctx = {"inputs": dict(inputs or {}),
               "zone": dict(_zone or {})}
        cache, order, stack, skipped = {}, [], [], []
        node_seconds, node_elements = {}, {}
        started = time.perf_counter()
        rss_start = rss_mib()

        def check_budget(node_id):
            if budget.max_nodes is not None and \
                    len(order) > budget.max_nodes:
                raise BudgetExceeded(
                    f"budget: {len(order)} nodes evaluated "
                    f"(max_nodes={budget.max_nodes}) at '{node_id}'.")
            elements = node_elements.get(node_id, 0)
            if budget.max_elements is not None and \
                    elements > budget.max_elements:
                raise BudgetExceeded(
                    f"budget: node '{node_id}' produced {elements} "
                    f"elements (max_elements={budget.max_elements}).")
            elapsed = time.perf_counter() - started
            if budget.max_seconds is not None and \
                    elapsed > budget.max_seconds:
                raise BudgetExceeded(
                    f"budget: {elapsed:.3f}s elapsed "
                    f"(max_seconds={budget.max_seconds}) at "
                    f"'{node_id}'.")
            if budget.max_rss_mib is not None and \
                    rss_mib() > budget.max_rss_mib:
                raise BudgetExceeded(
                    f"budget: RSS {rss_mib()} MiB "
                    f"(max_rss_mib={budget.max_rss_mib}) at "
                    f"'{node_id}'.")

        def sources_of(node_id, socket):
            return [l["from"] for l in self.links
                    if l["to"] == node_id and l["socket"] == socket]

        def visit(node_id):
            if node_id in cache:
                return cache[node_id]
            if node_id in stack:
                cycle = stack[stack.index(node_id):] + [node_id]
                raise GeometryNodeError(
                    f"node graph cycle: {' -> '.join(cycle)}. Fix: "
                    "remove one link in the loop (use repeat_zone "
                    "for repetition, switch for choice).")
            stack.append(node_id)
            node = self.nodes[node_id]
            _out, sockets, _params, fn, _doc = NODE_TYPES[node["type"]]
            t0 = time.perf_counter()
            if node["type"] in _LAZY_SWITCHES:
                switch_src = sources_of(node_id, "switch")
                flag = visit(switch_src[0]) if switch_src else \
                    node["params"].get("switch", True)
                chosen = "true" if flag else "false"
                other = "false" if flag else "true"
                skipped.extend(sources_of(node_id, other))
                chosen_src = sources_of(node_id, chosen)
                if chosen_src:
                    result = visit(chosen_src[0])
                    if isinstance(result, Geometry):
                        result = result.copy()
                elif node["type"] == "switch_value":
                    result = switch_value(
                        flag, node["params"].get("true_value", 1.0),
                        node["params"].get("false_value", 0.0))
                elif node["type"] == "switch_vector":
                    result = switch_vector(
                        flag, node["params"].get("true_value",
                                                 (0, 0, 1)),
                        node["params"].get("false_value", (0, 0, 0)))
                else:
                    raise GeometryNodeError(
                        f"node '{node_id}' ({node['type']}) input "
                        f"'{chosen}' is not connected.")
            else:
                values = {}
                for socket, (_type, required, multi) in \
                        sockets.items():
                    sources = sources_of(node_id, socket)
                    if not sources:
                        if required:
                            raise GeometryNodeError(
                                f"node '{node_id}' ({node['type']}) "
                                f"input '{socket}' is not connected. "
                                f"Fix: g.connect(source, "
                                f"'{node_id}', '{socket}').")
                        continue
                    values[socket] = [visit(s) for s in sources] \
                        if multi else visit(sources[0])
                try:
                    result = fn(ctx, values, node["params"])
                except GeometryNodeError:
                    raise
                except Exception as exc:
                    raise GeometryNodeError(
                        f"node '{node_id}' ({node['type']}): {exc}"
                    ) from None
            stack.pop()
            cache[node_id] = result
            order.append(node_id)
            node_seconds[node_id] = round(time.perf_counter() - t0, 6)
            node_elements[node_id] = _element_count(result)
            check_budget(node_id)
            return result

        result = visit(out_id)
        self.last_evaluated = out_id
        self.last_stats = {
            "output": out_id, "order": order, "skipped": skipped,
            "nodes": {n: {"type": self.nodes[n]["type"],
                          "seconds": node_seconds[n],
                          "elements": node_elements[n],
                          **(cache[n].describe()
                             if isinstance(cache[n], Geometry)
                             else {"field": cache[n].spec}
                             if isinstance(cache[n], Field)
                             else {"value": cache[n]})}
                      for n in order},
            "elapsed_s": round(time.perf_counter() - started, 6),
            "rss_mib_start": rss_start, "rss_mib_end": rss_mib(),
            "rss_mib_peak": peak_rss_mib(),
            "budget": {"max_nodes": budget.max_nodes,
                       "max_elements": budget.max_elements,
                       "max_seconds": budget.max_seconds,
                       "max_rss_mib": budget.max_rss_mib},
        }
        return result


A06Graph = Wave16GeometryNodes


def cheat_sheet_wave16():
    lines = ["wave16 A06 geometry nodes (import registers the nodes):",
             ""]
    for name in WAVE16_NODE_TYPES:
        out, sockets, params, _fn, doc = NODE_TYPES[name]
        ins = ", ".join(sockets) or "-"
        lines.append(f"  {name:26s} in[{ins}] -> {out}: {doc}")
        if params:
            lines.append(f"  {'':26s} params: "
                         f"{', '.join(sorted(params))}")
    lines += ["",
              "  g = Wave16GeometryNodes()  # lazy switch + budget",
              "  height = g.field_expression(expression=",
              "      'clamp(0.4 + noise(seed=3) * 2 + position.x*0.03,"
              " 0.3, 3)')",
              "  pts = g.store_attribute_filtered(pts, height,",
              "      name='height', selection=<field>, default=0.35)",
              "  pts = g.duplicate_elements(pts, amount=2,",
              "      offset=(0.2, 0.2, 0), selection=<field>)",
              "  pts = g.delete_elements(pts, <field>)  # True=deleted",
              "  out = g.switch_geometry(a, b, switch=True)  # lazy",
              "  geo = g.evaluate(out, max_elements=200000,",
              "                   max_seconds=10, max_rss_mib=1024)",
              "  g.validate(out); g.last_stats['skipped']"]
    return "\n".join(lines)
