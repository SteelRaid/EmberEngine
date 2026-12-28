"""ashen_easy.drivers -- Blender-style drivers / expressions, agent-easy.

A driver computes one numeric channel from other channels, the frame, or
time, with a *safe* expression (parsed with ``ast``, whitelist only -- no
``eval``, no attribute access, no imports, no dunders)::

    from ashen_easy.drivers import DriverSystem
    ds = DriverSystem()
    ds.add("Wheel.rotation.x", "-frame * 15")                 # spin
    ds.add("Piston.location.z", "1 + 0.4 * sin(radians(w))",
           variables={"w": "Wheel.rotation.x"})               # chained
    ds.add("Lamp.props.energy", "clamp(speed * 2, 0, 10)",
           variables={"speed": "Car.props.speed"})
    state = ds.evaluate(state, frame=12, fps=24)

State is a plain dict ``{name: {"location": (x,y,z), "rotation": (deg),
"scale": (x,y,z), "props": {k: number}}}`` -- the same shape
:mod:`ashen_easy.constraints` uses, so drivers and constraints compose:
evaluate drivers, then the constraint stack, per frame.  Input state is
never mutated.  ``evaluate_graph`` applies the result to a SceneGraph's
objects (duck-typed, no import cycle).

Channel paths: ``Name.location.x|y|z``, ``Name.rotation.z``,
``Name.scale.y``, ``Name.props.<key>``.  Object names may contain spaces
(only the last two dot-parts are parsed).  Expression names: variables,
``frame``, ``time`` (seconds), ``fps``, constants ``pi``/``tau``/``e`` and
functions sin cos tan asin acos atan atan2 sinh cosh tanh exp log log10
sqrt abs floor ceil round trunc sign min max clamp lerp radians degrees
pow hypot fmod.  Operators + - * / // % **, comparisons, ``and/or/not``
and ``a if cond else b``.  Trig is radians (Blender-like); use
``radians(deg)`` for degree channels.
"""
from __future__ import annotations

import ast
import copy
import math

__all__ = ["Driver", "DriverSystem", "DriverError", "parse_path",
           "get_channel", "set_channel", "evaluate_expression",
           "expression_names", "state_from_graph", "apply_state_to_graph",
           "evaluate_graph", "cheat_sheet", "DRIVER_TYPES",
           "VARIABLE_TYPES", "variable_value", "variable_dependencies"]

DRIVER_TYPES = ("scripted", "average", "sum", "min", "max")
VARIABLE_TYPES = ("single_property", "transform_channel", "distance",
                  "rotational_difference", "context_property")

_AXES = {"x": 0, "y": 1, "z": 2}
_CHANNELS = ("location", "rotation", "scale")


class DriverError(ValueError):
    """Bad expression / path / cycle, with a fix hint in the message."""


# ---------------------------------------------------------------- paths
def parse_path(path):
    """'Cube.location.z' -> ('Cube','location',2); 'Cube.props.speed' ->
    ('Cube','props','speed')."""
    if not isinstance(path, str) or "." not in path:
        raise DriverError(f"channel path must look like 'Name.location.z' "
                          f"or 'Name.props.key', got {path!r}")
    head, _, last = path.rpartition(".")
    name, _, channel = head.rpartition(".")
    if not name or channel not in _CHANNELS + ("props",):
        raise DriverError(f"bad channel path {path!r}; use "
                          f"Name.location|rotation|scale.x|y|z or Name.props.key")
    if channel == "props":
        if not last:
            raise DriverError(f"bad props path {path!r}")
        return name, channel, last
    if last not in _AXES:
        raise DriverError(f"axis must be x, y or z in {path!r}")
    return name, channel, _AXES[last]


def _blank():
    return {"location": (0.0, 0.0, 0.0), "rotation": (0.0, 0.0, 0.0),
            "scale": (1.0, 1.0, 1.0), "props": {}}


def _norm_state(state):
    out = {}
    for name, entry in (state or {}).items():
        e = _blank()
        for ch in _CHANNELS:
            if entry and ch in entry:
                v = tuple(float(x) for x in entry[ch])
                if len(v) != 3 or not all(math.isfinite(x) for x in v):
                    raise DriverError(f"{name}.{ch} must be 3 finite numbers")
                e[ch] = v
        if entry and entry.get("props"):
            e["props"] = {k: float(v) for k, v in entry["props"].items()}
        out[name] = e
    return out


def get_channel(state, path):
    name, channel, key = parse_path(path)
    if name not in state:
        raise DriverError(f"no object {name!r} in state (have: "
                          f"{', '.join(sorted(state)) or 'none'})")
    entry = state[name]
    if channel == "props":
        if key not in entry.get("props", {}):
            raise DriverError(f"{path!r}: prop not set on {name!r}")
        return float(entry["props"][key])
    return float(entry[channel][key])


def set_channel(state, path, value):
    name, channel, key = parse_path(path)
    value = float(value)
    if not math.isfinite(value):
        raise DriverError(f"driver for {path!r} produced non-finite {value}")
    entry = state.setdefault(name, _blank())
    if channel == "props":
        entry.setdefault("props", {})[key] = value
    else:
        v = list(entry[channel]); v[key] = value; entry[channel] = tuple(v)
    return value


# ------------------------------------------------------------ expressions
_FUNCS = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin,
    "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "exp": math.exp, "log": math.log, "log10": math.log10,
    "sqrt": math.sqrt, "abs": abs, "floor": math.floor, "ceil": math.ceil,
    "round": round, "trunc": math.trunc, "pow": pow, "hypot": math.hypot,
    "fmod": math.fmod, "radians": math.radians, "degrees": math.degrees,
    "min": min, "max": max,
    "sign": lambda x: (x > 0) - (x < 0),
    "clamp": lambda x, lo, hi: lo if x < lo else hi if x > hi else x,
    "lerp": lambda a, b, t: a + (b - a) * t,
}
_CONSTS = {"pi": math.pi, "tau": math.tau, "e": math.e}
_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
        ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
        ast.Pow: lambda a, b: a ** b}
_CMP = {ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b,
        ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
        ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}


def _parse(expr):
    if not isinstance(expr, str) or not expr.strip():
        raise DriverError("expression must be a non-empty string")
    if len(expr) > 500:
        raise DriverError("expression too long (max 500 chars)")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise DriverError(f"bad expression {expr!r}: {exc.msg}") from None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.Load, ast.BinOp, ast.UnaryOp,
                             ast.BoolOp, ast.Compare, ast.IfExp, ast.Call,
                             ast.Name, ast.Constant, ast.Add, ast.Sub,
                             ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
                             ast.Pow, ast.USub, ast.UAdd, ast.Not, ast.And,
                             ast.Or, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
                             ast.Eq, ast.NotEq)):
            if isinstance(node, ast.Constant) and (
                    isinstance(node.value, bool)
                    or not isinstance(node.value, (int, float))):
                raise DriverError(f"only numbers allowed, got {node.value!r}")
            if isinstance(node, ast.Call) and (
                    not isinstance(node.func, ast.Name) or node.keywords):
                raise DriverError("only plain function calls like sin(x) allowed")
            continue
        raise DriverError(f"not allowed in driver expression: "
                          f"{type(node).__name__} (no attributes, subscripts, "
                          f"imports or comprehensions)")
    return tree


def expression_names(expr):
    """Variable names an expression reads (excluding functions/constants)."""
    return sorted({n.id for n in ast.walk(_parse(expr))
                   if isinstance(n, ast.Name)} - set(_FUNCS) - set(_CONSTS))


def _eval(node, env):
    if isinstance(node, ast.Expression):
        return _eval(node.body, env)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in env:
            return float(env[node.id])
        if node.id in _CONSTS:
            return _CONSTS[node.id]
        raise DriverError(f"unknown name {node.id!r} in expression; bind it "
                          f"via variables={{'{node.id}': 'Obj.location.z'}}")
    if isinstance(node, ast.BinOp):
        return _BIN[type(node.op)](_eval(node.left, env),
                                   _eval(node.right, env))
    if isinstance(node, ast.UnaryOp):
        v = _eval(node.operand, env)
        return -v if isinstance(node.op, ast.USub) else \
            +v if isinstance(node.op, ast.UAdd) else (0.0 if v else 1.0)
    if isinstance(node, ast.BoolOp):
        vals = [_eval(v, env) for v in node.values]
        return float(all(vals) if isinstance(node.op, ast.And) else any(vals))
    if isinstance(node, ast.Compare):
        left = _eval(node.left, env)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval(comp, env)
            if not _CMP[type(op)](left, right):
                return 0.0
            left = right
        return 1.0
    if isinstance(node, ast.IfExp):
        return _eval(node.body if _eval(node.test, env) else node.orelse, env)
    if isinstance(node, ast.Call):
        fn = _FUNCS.get(node.func.id)
        if fn is None:
            raise DriverError(f"unknown function {node.func.id!r}; allowed: "
                              f"{', '.join(sorted(_FUNCS))}")
        return float(fn(*[_eval(a, env) for a in node.args]))
    raise DriverError(f"unsupported expression node {type(node).__name__}")


def evaluate_expression(expr, variables=None, *, frame=0.0, fps=24.0):
    """Evaluate one expression string against a {name: number} mapping."""
    env = {"frame": float(frame), "fps": float(fps),
           "time": float(frame) / float(fps) if fps else 0.0}
    env.update({k: float(v) for k, v in (variables or {}).items()})
    try:
        value = _eval(_parse(expr), env)
    except (ArithmeticError, ValueError) as exc:
        raise DriverError(f"expression {expr!r} failed: {exc}") from None
    if not math.isfinite(value):
        raise DriverError(f"expression {expr!r} gave non-finite {value}")
    return float(value)



# ------------------------------------------------------- driver variables
def _rot_matrix(rotation):
    rx, ry, rz = (math.radians(a) for a in rotation)
    cx, sx, cy, sy, cz, sz = (math.cos(rx), math.sin(rx), math.cos(ry),
                              math.sin(ry), math.cos(rz), math.sin(rz))
    return ((cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
            (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
            (-sy, cy * sx, cy * cx))


def _entry(state, name):
    if name not in state:
        raise DriverError(f"no object {name!r} in state (have: "
                          f"{', '.join(sorted(state)) or 'none'})")
    return state[name]


def variable_value(spec, state, frame=0.0):
    """Evaluate one driver variable spec (Blender variable types):

    - ``"Obj.location.z"`` / ``{"type":"single_property","path":...}``
    - ``{"type":"transform_channel","object":"Wheel","channel":"rotation",
      "axis":"x"}`` -- rotation returns **radians** (Blender), location/
      scale raw; ``"space":"local"`` is identity here (state is world),
      accepted for data compatibility.
    - ``{"type":"distance","objects":("A","B")}`` -- metres between origins
    - ``{"type":"rotational_difference","objects":("A","B")}`` -- angle in
      radians between the two objects' local +Y axes
    - number = constant, callable ``f(state, frame)``
    """
    if isinstance(spec, str):
        return get_channel(state, spec)
    if callable(spec):
        return float(spec(state, frame))
    if isinstance(spec, (int, float)):
        return float(spec)
    if not isinstance(spec, dict):
        raise DriverError(f"bad driver variable {spec!r}")
    kind = spec.get("type", "single_property")
    if kind == "context_property":
        # Blender Context Property variable: scene frame / fps / time.
        prop = spec.get("property", "frame")
        if prop == "frame":
            return float(frame)
        if prop in ("fps", "time"):
            fps = float(spec.get("fps", 24.0))
            return fps if prop == "fps" else float(frame) / fps
        raise DriverError(f"context property must be frame/fps/time, "
                          f"got {prop!r}")
    if kind == "single_property":
        return get_channel(state, spec["path"])
    if kind == "transform_channel":
        entry = _entry(state, spec["object"])
        channel = spec.get("channel", "location")
        if channel not in _CHANNELS:
            raise DriverError(f"transform channel must be one of {_CHANNELS}")
        axis = spec.get("axis", "x")
        idx = _AXES[axis] if isinstance(axis, str) else int(axis)
        value = float(entry[channel][idx])
        return math.radians(value) if channel == "rotation" else value
    if kind in ("distance", "rotational_difference"):
        a_name, b_name = spec.get("objects") or (spec.get("object"),
                                                 spec.get("target"))
        a, b = _entry(state, a_name), _entry(state, b_name)
        if kind == "distance":
            return math.dist(a["location"], b["location"])
        axes = []
        for entry in (a, b):
            m = _rot_matrix(entry["rotation"])
            axes.append(tuple(m[r][1] for r in range(3)))  # local +Y column
        dot = max(-1.0, min(1.0, sum(x * y for x, y in zip(*axes))))
        return math.acos(dot)
    raise DriverError(f"unknown variable type {kind!r}; "
                      f"have {', '.join(VARIABLE_TYPES)}")


def variable_dependencies(spec):
    """Channel paths a variable reads (for evaluation ordering)."""
    if isinstance(spec, str):
        return [spec]
    if not isinstance(spec, dict):
        return []
    kind = spec.get("type", "single_property")
    if kind == "single_property":
        return [spec["path"]]
    if kind == "transform_channel":
        axis = spec.get("axis", "x")
        axis = axis if isinstance(axis, str) else "xyz"[int(axis)]
        return [f"{spec['object']}.{spec.get('channel', 'location')}.{axis}"]
    if kind in ("distance", "rotational_difference"):
        a, b = spec.get("objects") or (spec.get("object"), spec.get("target"))
        channel = "location" if kind == "distance" else "rotation"
        return [f"{a}.{channel}.x", f"{b}.{channel}.x"]
    return []


def _validate_variable(name, src):
    if isinstance(src, str):
        parse_path(src)
    elif isinstance(src, dict):
        kind = src.get("type", "single_property")
        if kind not in VARIABLE_TYPES:
            raise DriverError(f"variable {name!r}: unknown type {kind!r}; "
                              f"have {', '.join(VARIABLE_TYPES)}")
        for dep in variable_dependencies(src):
            parse_path(dep)
    elif not (callable(src) or isinstance(src, (int, float))):
        raise DriverError(f"variable {name!r} must be a channel path, "
                          f"variable dict, number or callable")


# ---------------------------------------------------------------- driver
class Driver:
    """One driven channel. ``variables`` maps expression names to channel
    paths (str), variable dicts (see :func:`variable_value`), constants
    (number) or callables ``f(state, frame)``.

    ``driver_type``: 'scripted' (expression, default), or 'average' /
    'sum' / 'min' / 'max' over the variable values (Blender driver types;
    expression then optional). ``modifiers``: legacy tuples
    ('clamp', lo, hi) / ('scale', k) / ('offset', c), or FModifier objects
    from ashen_easy.animation (Generator/Noise/Limits/... evaluated at the
    frame), applied in order."""

    def __init__(self, target, expression=None, variables=None, *,
                 modifiers=(), mute=False, driver_type="scripted",
                 use_self=False):
        parse_path(target)
        if driver_type not in DRIVER_TYPES:
            raise DriverError(f"driver_type must be one of {DRIVER_TYPES}")
        if driver_type == "scripted" and not expression:
            raise DriverError("scripted driver needs an expression; or use "
                              "driver_type='average'/'sum'/'min'/'max'")
        if driver_type != "scripted" and not variables:
            raise DriverError(f"{driver_type} driver needs variables")
        self.target = target
        self.driver_type = driver_type
        self.expression = expression
        self._tree = _parse(expression) if expression else None
        self.variables = dict(variables or {})
        for name, src in self.variables.items():
            if not name.isidentifier() or name in _FUNCS or name in _CONSTS \
                    or name in ("frame", "time", "fps"):
                raise DriverError(f"bad variable name {name!r}")
            _validate_variable(name, src)
        if expression:
            missing = [n for n in expression_names(expression)
                       if n not in self.variables
                       and n not in ("frame", "time", "fps")
                       and not (use_self and n.startswith("self_"))]
            if missing:
                raise DriverError(
                    f"expression uses unbound {missing}; pass "
                    f"variables={{{missing[0]!r}: 'Obj.location.z'}}")
        self.modifiers = []
        for m in modifiers:
            if isinstance(m, (tuple, list)):
                m = tuple(m)
                if not m or m[0] not in ("clamp", "scale", "offset") or \
                        len(m) != (3 if m[0] == "clamp" else 2):
                    raise DriverError(
                        f"bad modifier {m!r}; use ('clamp',lo,hi), "
                        f"('scale',k), ('offset',c) or an FModifier")
            elif not hasattr(m, "wrap"):
                raise DriverError(f"bad modifier {m!r}; use a tuple or "
                                  f"an ashen_easy.animation FModifier")
            self.modifiers.append(m)
        self.mute = bool(mute)
        # Blender Use Self: expression may read `self_<channel>` of the
        # driven object (self_location_z, self_rotation_x, self_scale_y).
        self.use_self = bool(use_self)
        if use_self and expression:
            missing = [n for n in expression_names(expression)
                       if n.startswith("self_") and n not in self.variables]
            # self_* names are bound at evaluation, not via variables
            self._self_names = missing
        else:
            self._self_names = []

    @property
    def dependencies(self):
        deps = []
        for src in self.variables.values():
            deps.extend(variable_dependencies(src))
        return deps

    def value(self, state, frame=0.0, fps=24.0):
        env = {"frame": float(frame), "fps": float(fps),
               "time": float(frame) / float(fps) if fps else 0.0}
        for name, src in self.variables.items():
            env[name] = variable_value(src, state, frame)
        if self.use_self:
            owner = parse_path(self.target)[0]
            for name in self._self_names:
                parts = name.split("_")
                if len(parts) != 3 or parts[1] not in _CHANNELS \
                        or parts[2] not in _AXES:
                    raise DriverError(
                        f"bad self variable {name!r}; use "
                        f"self_location_z / self_rotation_x / self_scale_y")
                env[name] = get_channel(
                    state, f"{owner}.{parts[1]}.{parts[2]}")
        try:
            if self.driver_type == "scripted":
                v = _eval(self._tree, env)
            else:
                vals = [env[n] for n in self.variables]
                v = {"average": sum(vals) / len(vals), "sum": sum(vals),
                     "min": min(vals), "max": max(vals)}[self.driver_type]
        except (ArithmeticError, ValueError) as exc:
            raise DriverError(f"driver {self.target} = {self.expression!r} "
                              f"failed: {exc}") from None
        for m in self.modifiers:
            if isinstance(m, tuple):
                if m[0] == "clamp":
                    v = min(max(v, m[1]), m[2])
                elif m[0] == "scale":
                    v *= m[1]
                else:
                    v += m[1]
            else:  # FModifier: raw value is constant w.r.t. frame
                v = m.wrap(lambda _x, _v=v: _v)(float(frame))
        if not math.isfinite(v):
            raise DriverError(f"driver {self.target} gave non-finite {v}")
        return float(v)

    def to_dict(self):
        def clean(v):
            if isinstance(v, dict):
                return {k: list(x) if isinstance(x, tuple) else x
                        for k, x in v.items()}
            return v
        return {"target": self.target, "expression": self.expression,
                "driver_type": self.driver_type,
                "variables": {k: clean(v) for k, v in self.variables.items()
                              if not callable(v)},
                "modifiers": [list(m) if isinstance(m, tuple) else m.to_dict()
                              for m in self.modifiers],
                "mute": self.mute, "use_self": self.use_self}

    @classmethod
    def from_dict(cls, d):
        modifiers = []
        for m in d.get("modifiers", ()):
            if isinstance(m, dict):
                from .animation import modifier_from_dict
                modifiers.append(modifier_from_dict(m))
            else:
                modifiers.append(tuple(m))
        return cls(d["target"], d.get("expression"), d.get("variables"),
                   modifiers=modifiers, mute=d.get("mute", False),
                   driver_type=d.get("driver_type", "scripted"),
                   use_self=d.get("use_self", False))

    def __repr__(self):
        return f"Driver({self.target!r} = {self.expression!r})"

    def copy_to(self, target):
        """Copy Driver: same expression/variables driving ``target``."""
        return Driver.from_dict({**self.to_dict(), "target": target})

    def rename_variable(self, old, new):
        """Rename a variable and its uses in the expression."""
        if old not in self.variables:
            raise DriverError(f"no variable {old!r}; have "
                              f"{sorted(self.variables)}")
        if not new.isidentifier() or new in self.variables:
            raise DriverError(f"bad new variable name {new!r}")
        self.variables[new] = self.variables.pop(old)
        if self.expression:
            import re as _re
            self.expression = _re.sub(rf"\b{_re.escape(old)}\b", new,
                                      self.expression)
            self._tree = _parse(self.expression)
        return self

    def report(self, state, frame=0.0, fps=24.0):
        """Error report for this driver: never raises for an evaluation
        failure -- returns {ok, target, expression, value|error,
        variables, dependencies, mute} so a broken driver is reported
        (Blender driver error report) instead of killing evaluation."""
        base = {"target": self.target, "expression": self.expression,
                "driver_type": self.driver_type, "mute": self.mute,
                "dependencies": self.dependencies}
        if self.mute:
            return {**base, "ok": True, "value": None, "variables": {}}
        try:
            variables = {n: variable_value(src, state, frame)
                         for n, src in self.variables.items()}
            return {**base, "ok": True, "variables": variables,
                    "value": self.value(state, frame, fps)}
        except Exception as exc:  # report, do not propagate
            return {**base, "ok": False, "variables": {},
                    "value": None,
                    "error": f"{type(exc).__name__}: {exc}"}

    def debug(self, state, frame=0.0, fps=24.0):
        """Driver debug info: variable values + result at ``frame``."""
        return {"target": self.target, "expression": self.expression,
                "driver_type": self.driver_type, "mute": self.mute,
                "variables": {n: variable_value(src, state, frame)
                              for n, src in self.variables.items()},
                "dependencies": self.dependencies,
                "value": self.value(state, frame, fps)}


class DriverSystem:
    """Ordered set of drivers, evaluated in dependency order (a driver
    reading another driven channel sees its new value). Cycles raise."""

    def __init__(self, drivers=()):
        self._drivers = {}
        for d in drivers:
            self.add_driver(d)

    def add(self, target, expression=None, variables=None, **kw):
        return self.add_driver(Driver(target, expression, variables, **kw))

    def add_driver(self, driver):
        if driver.target in self._drivers:
            raise DriverError(f"channel {driver.target!r} already driven; "
                              f"remove it first")
        self._drivers[driver.target] = driver
        return driver

    def remove(self, target):
        if target not in self._drivers:
            raise DriverError(f"no driver on {target!r}")
        del self._drivers[target]

    def __len__(self):
        return len(self._drivers)

    def __contains__(self, target):
        return target in self._drivers

    @property
    def targets(self):
        return list(self._drivers)

    def _order(self):
        order, mark = [], {}

        def visit(target, stack):
            state = mark.get(target, 0)
            if state == 2:
                return
            if state == 1:
                cycle = stack[stack.index(target):] + [target]
                raise DriverError("driver cycle: " + " -> ".join(cycle))
            mark[target] = 1
            for dep in self._drivers[target].dependencies:
                if dep in self._drivers and not self._drivers[dep].mute:
                    visit(dep, stack + [target])
            mark[target] = 2
            order.append(target)

        for t in self._drivers:
            if not self._drivers[t].mute:
                visit(t, [])
        return order

    def evaluate(self, state, frame=0.0, fps=24.0):
        """New state with every unmuted driver applied (input untouched)."""
        out = _norm_state(copy.deepcopy(state))
        for target in self._order():
            d = self._drivers[target]
            set_channel(out, target, d.value(out, frame, fps))
        return out

    def report(self, state, frame=0.0, fps=24.0):
        """Whole-system driver error report, evaluated in dependency
        order on a copy: good drivers apply, broken ones are reported
        and leave their channel unchanged, cycles are reported.
        Returns {ok, frame, errors, drivers:[...], state}."""
        out = _norm_state(copy.deepcopy(state))
        reports = []
        try:
            order = self._order()
        except DriverError as exc:
            for d in self._drivers.values():
                r = d.report(out, frame, fps)
                if not d.mute:
                    r = {**r, "ok": False, "value": None,
                         "error": f"DriverError: {exc}"}
                reports.append(r)
            return {"ok": False, "frame": float(frame),
                    "errors": sum(1 for r in reports if not r["ok"]),
                    "drivers": reports, "state": out}
        for target in order:
            d = self._drivers[target]
            r = d.report(out, frame, fps)
            reports.append(r)
            if r["ok"] and r["value"] is not None:
                set_channel(out, target, r["value"])
        for d in self._drivers.values():
            if d.mute:
                reports.append(d.report(out, frame, fps))
        return {"ok": all(r["ok"] for r in reports),
                "frame": float(frame),
                "errors": sum(1 for r in reports if not r["ok"]),
                "drivers": reports, "state": out}

    def sample_frames(self, state, frames, fps=24.0):
        return [self.evaluate(state, f, fps) for f in frames]

    def to_dict(self):
        return {"drivers": [d.to_dict() for d in self._drivers.values()]}

    @classmethod
    def from_dict(cls, d):
        return cls([Driver.from_dict(x) for x in d.get("drivers", ())])


# ----------------------------------------------------------- SceneGraph
def state_from_graph(graph):
    return {name: {"location": tuple(o.transform.location),
                   "rotation": tuple(o.transform.rotation),
                   "scale": tuple(o.transform.scale),
                   "props": dict(getattr(o, "props", {}) or {})}
            for name, o in graph.objects.items()}


def apply_state_to_graph(graph, state):
    for name, entry in state.items():
        obj = graph.objects.get(name)
        if obj is None:
            continue
        obj.transform.location = tuple(entry["location"])
        obj.transform.rotation = tuple(entry["rotation"])
        obj.transform.scale = tuple(entry["scale"])
        if hasattr(obj, "props"):
            obj.props.update(entry.get("props", {}))
    return graph


def evaluate_graph(graph, drivers=None, stacks=None, frame=0.0, fps=24.0):
    """One frame: drivers first, then each object's constraint stack
    (``stacks`` = {object_name: ConstraintStack}), written back to graph.
    Returns the evaluated state dict."""
    state = state_from_graph(graph)
    if drivers is not None:
        state = drivers.evaluate(state, frame, fps)
    for name, stack in (stacks or {}).items():
        state = stack.evaluate(state, name, frame=frame, fps=fps)
    apply_state_to_graph(graph, state)
    return state


def cheat_sheet():
    return ("drivers: DriverSystem().add('Wheel.rotation.x','-frame*15'); "
            "add('Piston.location.z','1+0.4*sin(radians(w))',"
            "variables={'w':'Wheel.rotation.x'}); "
            "evaluate(state, frame, fps) -> new state; "
            "evaluate_graph(graph, drivers, stacks, frame) writes back. "
            "Types scripted/average/sum/min/max; variables: path, "
            "{'type':'transform_channel','object','channel','axis'} "
            "(rotation=radians), {'type':'distance','objects':(a,b)}, "
            "{'type':'rotational_difference','objects':(a,b)}; "
            "modifiers: tuples or animation FModifiers. "
            "Safe expressions only (no eval/attributes).")
