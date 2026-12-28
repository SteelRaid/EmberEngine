"""Geometry-nodes-lite scatter / instance / attribute ops for Ashen.

The Blender Geometry Nodes workflow, minus the node graph::

    from ashen_easy.scatter import (
        scatter_points, instance_on_points, forest, rocks, add_forest,
        forest_scene,
    )
    from ashen_easy import EasyScene

    # 1. Distribute points (seeded: same seed -> same points, always)
    pts = scatter_points(80, size=(30, 20), seed=7, min_distance=1.5,
                         avoid=[(0, 0, 4)])          # clearing at origin

    # 2. Attributes, like Store Named Attribute / Random Value nodes
    pts = pts.with_attribute("scale", lambda p, i: 0.7 + p[0] / 60)
    pts = pts.filter_attribute("random", lo=0.2)     # Delete Geometry lite

    # 3. Instance on Points (weighted variants, seeded rotation/scale)
    trees = instance_on_points(pts, variants={
        "pine": [{"shape": "cylinder", "radius": 0.09, "height": 1.1,
                  "color": "brown"},
                 {"shape": "cone", "radius": 0.85, "height": 2.6,
                  "at": [0, 0, 0.9], "color": "green", "_tint": True}],
        "oak":  {"shape": "sphere", "radius": 1.0, "at": [0, 0, 1.2],
                 "color": "sage"},
    }, weights={"pine": 3, "oak": 1}, seed=7)

    # 4. Realize Instances into an EasyScene (or a raw ashen_core Scene)
    easy = EasyScene(lighting="morning", ground="sage")
    trees.add_to_easy(easy)
    scene, camera = easy.build()

    # Or skip straight to a preset:
    scene, camera = forest_scene(count=70, seed=7)   # see below
    add_forest(easy, count=50, seed=3)               # into your scene
    boulders = rocks(count=40, seed=11)              # InstanceSet, unrealized

Conventions match Ashen Core / ashen_easy: metres, Z-up, ground top z=0,
an item's ``at`` is its base.  A variant spec is one ashen_easy item dict,
or a *list* of item dicts for a composite (trunk + canopy); list offsets
are rotated by the instance's Z rotation and multiplied by its scale.
A part flagged ``"_tint": True`` takes the instance's ``color`` attribute
(so canopies vary but trunks stay brown); the flag is stripped before the
spec reaches EasyScene.  Everything here is deterministic per seed and
stdlib-only; realizing into a Scene only duck-types ``scene.add`` /
``easy.add_item``, so point maths never needs a GPU stack.
"""
from __future__ import annotations

import difflib
import math
import random
from dataclasses import dataclass, field

__all__ = [
    "ScatterError", "PointCloud", "Instance", "InstanceSet",
    "scatter_points", "grid_points", "ring_points", "line_points",
    "instance_on_points", "scatter_instances", "scatter_into",
    "random_attribute", "noise_attribute", "distance_attribute",
    "remap_attribute", "normalize_attribute", "math_attribute",
    "color_ramp_attribute", "value_noise", "noise_mask", "radial_mask",
    "clearing_mask", "forest", "rocks", "add_forest", "add_rocks",
    "forest_scene", "rocks_scene", "scatter_preset", "preset_scatter_scene",
    "SCATTER_PRESETS", "DISTRIBUTIONS", "cheat_sheet",
]

DISTRIBUTIONS = ("rect", "disc", "ring", "line", "grid")
SCATTER_PRESETS = {
    "forest": "pine/oak/birch trees with a centre clearing",
    "rocks": "flattened granite/basalt/sandstone boulders, tilted and sunk",
}


class ScatterError(ValueError):
    """A mistake with the fix written into the message."""


# --------------------------------------------------------------------------
# Validation helpers (every error says how to fix it)
# --------------------------------------------------------------------------
def _suggest(word, options):
    close = difflib.get_close_matches(str(word), list(options), n=1, cutoff=0.5)
    return f" Did you mean '{close[0]}'?" if close else ""


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v)


def _num(v, what, example, lo=None, hi=None, strict_lo=False):
    if not _is_num(v):
        raise ScatterError(f"{what} must be a finite number, got {v!r}. "
                           f"Example: {example}.")
    v = float(v)
    if lo is not None and (v <= lo if strict_lo else v < lo):
        raise ScatterError(f"{what} must be {'>' if strict_lo else '>='} {lo}, "
                           f"got {v}. Example: {example}.")
    if hi is not None and v > hi:
        raise ScatterError(f"{what} must be <= {hi}, got {v}. Example: {example}.")
    return v


def _count(v, what="count", allow_zero=True):
    if not isinstance(v, int) or isinstance(v, bool) or v < (0 if allow_zero else 1):
        raise ScatterError(f"{what} must be a whole number >= "
                           f"{0 if allow_zero else 1}, got {v!r}. Example: count=80.")
    return v


def _vec(v, what, example, dims=(2, 3)):
    try:
        items = tuple(float(x) for x in v)
    except (TypeError, ValueError):
        raise ScatterError(f"{what} must be numbers, got {v!r}. "
                           f"Example: {example}.") from None
    if len(items) not in dims or not all(math.isfinite(x) for x in items):
        raise ScatterError(f"{what} must be {' or '.join(map(str, dims))} finite "
                           f"numbers, got {v!r}. Example: {example}.")
    return items


def _range(v, what, example, lo=None):
    """Number -> (v, v); (low, high) -> validated pair."""
    if _is_num(v):
        v = (float(v), float(v))
    else:
        v = _vec(v, what, example, dims=(2,))
    if v[1] < v[0]:
        raise ScatterError(f"{what} range low must be <= high, got {v}. "
                           f"Example: {example}.")
    if lo is not None and v[0] < lo:
        raise ScatterError(f"{what} must be >= {lo}, got {v}. Example: {example}.")
    return v


def _seed(v):
    if not isinstance(v, (int, str)) or isinstance(v, bool):
        raise ScatterError(f"seed must be an int or string, got {v!r}. "
                           "Example: seed=7. Same seed = same result.")
    return v


def _rng(seed):
    return random.Random(_seed(seed))


def _smoothstep(a, b, x):
    if a == b:
        return 1.0 if x >= b else 0.0
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


# --------------------------------------------------------------------------
# PointCloud: positions + named attributes (the GN "points" domain)
# --------------------------------------------------------------------------
@dataclass
class PointCloud:
    """Points with named per-point attributes. Ops return new clouds."""

    positions: list = field(default_factory=list)
    attributes: dict = field(default_factory=dict)
    seed: object = field(default=None, compare=False, repr=False)

    @classmethod
    def _trusted(cls, positions, attributes, seed):
        """Skip per-point revalidation (Rust fast path: positions are
        already finite float triples, attributes already length-matched).
        Internal: callers must guarantee both."""
        cloud = object.__new__(cls)
        cloud.positions = positions
        cloud.attributes = attributes
        cloud.seed = seed
        return cloud

    def __post_init__(self):
        self.positions = [self._pos(p) for p in self.positions]
        self.attributes = {str(k): list(v) for k, v in dict(self.attributes).items()}
        for name, values in self.attributes.items():
            if len(values) != len(self.positions):
                raise ScatterError(
                    f"attribute '{name}' has {len(values)} values for "
                    f"{len(self.positions)} points. Fix: one value per point, "
                    f"or a single value via with_attribute('{name}', value).")

    @staticmethod
    def _pos(p):
        x, y, *rest = _vec(p, "point position", "(1.5, -2, 0)  # x, y, z")
        return (x, y, rest[0] if rest else 0.0)

    def __len__(self):
        return len(self.positions)

    def __iter__(self):
        return iter(self.positions)

    @property
    def points(self):
        return list(self.positions)

    def copy(self):
        return PointCloud(list(self.positions),
                          {k: list(v) for k, v in self.attributes.items()},
                          seed=self.seed)

    def attribute(self, name, default=None):
        """Values of one attribute; ``default`` fills a missing attribute."""
        if name in self.attributes:
            return list(self.attributes[name])
        if default is not None:
            return [default] * len(self)
        raise ScatterError(
            f"No attribute '{name}'.{_suggest(name, self.attributes)} "
            f"Available: {', '.join(sorted(self.attributes)) or '(none)'}. "
            f"Add one with .with_attribute('{name}', value_or_fn).")

    def has_attribute(self, name):
        return name in self.attributes

    def with_attribute(self, name, values):
        """Store Named Attribute. ``values``: scalar, list, or fn(pos, i)."""
        if callable(values):
            vals = [values(p, i) for i, p in enumerate(self.positions)]
        elif isinstance(values, (list, tuple)):
            vals = list(values)
            if len(vals) != len(self):
                raise ScatterError(
                    f"attribute '{name}' needs {len(self)} values (one per "
                    f"point), got {len(vals)}. Fix: pass a list that long, a "
                    "single value to broadcast, or fn(position, index).")
        else:
            vals = [values] * len(self)
        out = self.copy()
        out.attributes[str(name)] = vals
        return out

    def map_attribute(self, name, fn, out=None):
        """Transform one attribute value-by-value: fn(value, pos, i)."""
        vals = self.attribute(name)
        return self.with_attribute(out or name,
                                   [fn(v, p, i) for i, (v, p)
                                    in enumerate(zip(vals, self.positions))])

    def drop_attribute(self, name):
        self.attribute(name)  # raises with the fix if missing
        out = self.copy()
        del out.attributes[name]
        return out

    def filter(self, predicate):
        """Delete Geometry lite: keep points where predicate/mask is true.

        ``predicate`` is fn(position, index, attributes_dict) or a bool list.
        """
        if callable(predicate):
            keep = [bool(predicate(p, i, self.attributes))
                    for i, p in enumerate(self.positions)]
        elif isinstance(predicate, (list, tuple)):
            if len(predicate) != len(self):
                raise ScatterError(
                    f"filter mask needs {len(self)} booleans, got "
                    f"{len(predicate)}. Fix: one True/False per point, or "
                    "fn(position, index, attributes).")
            keep = [bool(v) for v in predicate]
        else:
            raise ScatterError(f"filter needs a function or bool list, got "
                               f"{predicate!r}. Example: "
                               ".filter(lambda p, i, a: p[0] > 0).")
        return PointCloud(
            [p for p, k in zip(self.positions, keep) if k],
            {name: [v for v, k in zip(vals, keep) if k]
             for name, vals in self.attributes.items()},
            seed=self.seed)

    def filter_attribute(self, name, lo=None, hi=None):
        """Keep points whose numeric attribute lies within [lo, hi]."""
        vals = self.attribute(name)
        for v in vals:
            if not _is_num(v):
                raise ScatterError(f"filter_attribute needs numbers; attribute "
                                   f"'{name}' contains {v!r}. Fix: filter on a "
                                   "numeric attribute like 'random'.")
        return self.filter(lambda p, i, a: (lo is None or vals[i] >= lo)
                           and (hi is None or vals[i] <= hi))

    def join(self, other):
        """Join Geometry lite: attributes union, missing values become None."""
        if not isinstance(other, PointCloud):
            raise ScatterError(f"join needs another PointCloud, got {other!r}. "
                               "Example: cloud.join(scatter_points(20, seed=2)).")
        names = list(self.attributes) + [n for n in other.attributes
                                         if n not in self.attributes]
        attrs = {n: self.attributes.get(n, [None] * len(self))
                 + other.attributes.get(n, [None] * len(other)) for n in names}
        return PointCloud(self.positions + other.positions, attrs, seed=self.seed)

    __add__ = join

    def transformed(self, translate=(0, 0, 0), rotate_z=0.0, scale=1.0,
                    center=(0, 0, 0)):
        """Move/rotate (degrees about Z)/scale all points about ``center``."""
        tx, ty, tz = self._pos(translate)
        cx, cy, cz = self._pos(center)
        if _is_num(scale):
            sx = sy = sz = _num(scale, "scale", "scale=2", lo=0, strict_lo=True)
        else:
            sx, sy, sz = _vec(scale, "scale", "scale=(1, 1, 2)", dims=(3,))
            if min(sx, sy, sz) <= 0:
                raise ScatterError(f"scale values must be > 0, got {scale!r}.")
        a = math.radians(_num(rotate_z, "rotate_z", "rotate_z=45"))
        cos_a, sin_a = math.cos(a), math.sin(a)
        out = []
        for x, y, z in self.positions:
            dx, dy = (x - cx) * sx, (y - cy) * sy
            out.append((cx + dx * cos_a - dy * sin_a + tx,
                        cy + dx * sin_a + dy * cos_a + ty,
                        cz + (z - cz) * sz + tz))
        return PointCloud(out, {k: list(v) for k, v in self.attributes.items()},
                          seed=self.seed)

    def bounds(self):
        """((minx, miny, minz), (maxx, maxy, maxz))."""
        if not self.positions:
            raise ScatterError("bounds() of an empty PointCloud. Fix: scatter "
                               "at least one point first (count>=1).")
        return (tuple(min(p[i] for p in self.positions) for i in range(3)),
                tuple(max(p[i] for p in self.positions) for i in range(3)))

    def describe(self):
        info = {"points": len(self), "attributes": sorted(self.attributes),
                "seed": self.seed}
        if self.positions:
            info["bounds"] = self.bounds()
        return info

    def to_dict(self):
        return {"positions": [list(p) for p in self.positions],
                "attributes": {k: list(v) for k, v in self.attributes.items()},
                "seed": self.seed}

    @classmethod
    def from_dict(cls, data):
        try:
            return cls(data["positions"], data.get("attributes", {}),
                       seed=data.get("seed"))
        except (TypeError, KeyError) as exc:
            raise ScatterError(f"Not a PointCloud dict ({exc}). Fix: pass the "
                               "dict from cloud.to_dict().") from exc


# --------------------------------------------------------------------------
# Attribute ops (standalone, node-style; each returns a new cloud)
# --------------------------------------------------------------------------
def random_attribute(cloud, name="random_value", low=0.0, high=1.0, seed=0,
                     integer=False, choices=None):
    """Random Value node: seeded floats in [low, high], ints, or choices."""
    rng = _rng(seed)
    if choices is not None:
        choices = list(choices)
        if not choices:
            raise ScatterError("choices must not be empty. "
                               "Example: choices=['pine', 'oak'].")
        return cloud.with_attribute(name, [rng.choice(choices)
                                           for _ in range(len(cloud))])
    lo, hi = _range((low, high), name, "low=0.5, high=1.5")
    if integer:
        return cloud.with_attribute(
            name, [rng.randint(math.ceil(lo), math.floor(hi))
                   for _ in range(len(cloud))])
    return cloud.with_attribute(name, [rng.uniform(lo, hi)
                                       for _ in range(len(cloud))])


def _hash01(seed, ix, iy):
    """Deterministic lattice hash -> [0, 1). Stable across runs/platforms."""
    h = (int(seed) if isinstance(seed, int) else
         sum((i + 1) * ord(c) for i, c in enumerate(str(seed))))
    h = (h * 374761393 + ix * 668265263 + iy * 2246822519) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFF) / 0x1000000


def value_noise(x, y, seed=0, scale=0.15):
    """Smooth seeded 2D value noise in [0, 1] (clumps, clearings, wear)."""
    scale = _num(scale, "noise scale", "scale=0.15", lo=0, strict_lo=True)
    gx, gy = x * scale, y * scale
    ix, iy = math.floor(gx), math.floor(gy)
    fx, fy = gx - ix, gy - iy
    ux, uy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a = _hash01(seed, ix, iy) + (_hash01(seed, ix + 1, iy)
                                 - _hash01(seed, ix, iy)) * ux
    b = _hash01(seed, ix, iy + 1) + (_hash01(seed, ix + 1, iy + 1)
                                     - _hash01(seed, ix, iy + 1)) * ux
    return a + (b - a) * uy


def noise_attribute(cloud, name="noise", seed=0, scale=0.15, low=0.0, high=1.0):
    """Store value-noise at each point, remapped into [low, high]."""
    lo, hi = _range((low, high), name, "low=0, high=1")
    return cloud.with_attribute(
        name, [lo + (hi - lo) * value_noise(p[0], p[1], seed=seed, scale=scale)
               for p in cloud.positions])


def distance_attribute(cloud, name="distance", to=(0, 0, 0), flat=True):
    """Distance to a point, or to the nearest of several points.

    ``flat=True`` measures on the ground plane (XY), ignoring height.
    """
    targets = [to] if _is_num(to[0]) else list(to)
    targets = [PointCloud._pos(t) for t in targets]
    if not targets:
        raise ScatterError("distance_attribute needs at least one target. "
                           "Example: to=(0, 0, 0) or to=[(0,0), (5,5)].")
    def dist(p):
        return min(math.hypot(p[0] - t[0], p[1] - t[1]) if flat else
                   math.dist(p, t) for t in targets)
    return cloud.with_attribute(name, [dist(p) for p in cloud.positions])


def remap_attribute(cloud, name, from_range=(0.0, 1.0), to_range=(0.0, 1.0),
                    clamp=True, out=None):
    """Map Range node: linear remap of a numeric attribute."""
    flo, fhi = _range(from_range, "from_range", "from_range=(0, 10)")
    tlo, thi = _range(to_range, "to_range", "to_range=(0.5, 1.5)")
    if flo == fhi:
        raise ScatterError(f"from_range must span a range, got {from_range}. "
                           "Example: from_range=(0, 10).")
    def remap(v, p, i):
        if not _is_num(v):
            raise ScatterError(f"remap needs numbers; attribute '{name}' "
                               f"contains {v!r}.")
        t = (v - flo) / (fhi - flo)
        if clamp:
            t = min(1.0, max(0.0, t))
        return tlo + t * (thi - tlo)
    return cloud.map_attribute(name, remap, out=out)


def normalize_attribute(cloud, name, out=None):
    """Rescale a numeric attribute so its min->0 and max->1 (flat -> 0)."""
    vals = cloud.attribute(name)
    if not vals:
        return cloud.with_attribute(out or name, [])
    if not all(_is_num(v) for v in vals):
        raise ScatterError(f"normalize needs numbers; attribute '{name}' "
                           "contains non-numbers.")
    lo, hi = min(vals), max(vals)
    return cloud.with_attribute(
        out or name, [0.0 if hi == lo else (v - lo) / (hi - lo) for v in vals])


_MATH_OPS = {"add": lambda a, b: a + b, "subtract": lambda a, b: a - b,
             "multiply": lambda a, b: a * b, "divide": lambda a, b: a / b,
             "min": min, "max": max, "power": lambda a, b: a ** b}


def math_attribute(cloud, name, operation, value, out=None):
    """Math node: attribute <operation> value, per point."""
    op = str(operation).strip().lower()
    op = {"+": "add", "-": "subtract", "*": "multiply", "/": "divide"}.get(op, op)
    if op not in _MATH_OPS:
        raise ScatterError(f"Unknown math operation '{operation}'."
                           f"{_suggest(op, _MATH_OPS)} Valid operations: "
                           f"{', '.join(sorted(_MATH_OPS))} (or + - * /).")
    value = _num(value, "math value", "value=2")
    if op == "divide" and value == 0:
        raise ScatterError("Cannot divide an attribute by 0. "
                           "Fix: value=2 (any non-zero number).")
    return cloud.map_attribute(name, lambda v, p, i: _MATH_OPS[op](v, value),
                               out=out)


def _hex_rgb(color):
    if isinstance(color, str) and not color.startswith("#"):
        try:  # named ashen_easy color, if the package is importable
            from .scene_easy import COLORS
            color = COLORS.get(color.strip().lower(), color)
        except Exception:
            pass
    text = str(color).removeprefix("#")
    if len(text) != 6 or any(c not in "0123456789abcdefABCDEF" for c in text):
        raise ScatterError(f"Color '{color}' is not a name or '#rrggbb' hex. "
                           "Example: '#3e7c4f' or 'green'.")
    return tuple(int(text[i:i + 2], 16) for i in (0, 2, 4))


def color_ramp_attribute(cloud, name, stops, out="color"):
    """Color Ramp node: numeric attribute -> '#rrggbb' via gradient stops.

    ``stops`` is [(position, color), ...], e.g. [(0, 'sand'), (1, 'green')].
    Pair with a ``"_tint": True`` variant part to colour instances by it.
    """
    try:
        parsed = sorted((_num(pos, "ramp stop position", "(0.5, 'red')"),
                         _hex_rgb(col)) for pos, col in stops)
    except (TypeError, ValueError) as exc:
        if isinstance(exc, ScatterError):
            raise
        raise ScatterError("stops must be [(position, color), ...]. Example: "
                           "stops=[(0, 'sand'), (1, 'green')].") from exc
    if len(parsed) < 2:
        raise ScatterError("color ramp needs at least 2 stops. Example: "
                           "stops=[(0, 'sand'), (1, 'green')].")
    def ramp(v, p, i):
        if not _is_num(v):
            raise ScatterError(f"color ramp needs numbers; attribute '{name}' "
                               f"contains {v!r}.")
        if v <= parsed[0][0]:
            rgb = parsed[0][1]
        elif v >= parsed[-1][0]:
            rgb = parsed[-1][1]
        else:
            for (p0, c0), (p1, c1) in zip(parsed, parsed[1:]):
                if p0 <= v <= p1:
                    t = 0.0 if p1 == p0 else (v - p0) / (p1 - p0)
                    rgb = tuple(round(a + (b - a) * t) for a, b in zip(c0, c1))
                    break
        return "#%02x%02x%02x" % rgb
    return cloud.map_attribute(name, ramp, out=out)


# --------------------------------------------------------------------------
# Density masks: callables (x, y) -> probability 0..1 for scatter_points
# --------------------------------------------------------------------------
def noise_mask(seed=0, scale=0.12, threshold=0.5, softness=0.25):
    """Clumpy mask: points gather where the noise is high, thin elsewhere."""
    threshold = _num(threshold, "noise threshold", "threshold=0.5", lo=0, hi=1)
    softness = _num(softness, "noise softness", "softness=0.25", lo=0)
    def mask(x, y):
        n = value_noise(x, y, seed=seed, scale=scale)
        return _smoothstep(threshold - softness / 2,
                           threshold + softness / 2, n)
    return mask


def radial_mask(center=(0, 0), inner=2.0, outer=6.0, invert=False):
    """1 inside ``inner``, fading to 0 at ``outer`` (invert: a clearing)."""
    cx, cy = _vec(center, "mask centre", "center=(0, 0)", dims=(2, 3))[:2]
    inner = _num(inner, "mask inner radius", "inner=2", lo=0)
    outer = _num(outer, "mask outer radius", "outer=6", lo=0)
    if outer < inner:
        raise ScatterError(f"outer ({outer}) must be >= inner ({inner}). "
                           "Example: inner=2, outer=6.")
    def mask(x, y):
        p = 1.0 - _smoothstep(inner, outer, math.hypot(x - cx, y - cy))
        return 1.0 - p if invert else p
    return mask


def clearing_mask(center=(0, 0), radius=4.0, softness=2.0):
    """Keep points out of a soft-edged circle (a forest clearing / path)."""
    return radial_mask(center=center, inner=radius,
                       outer=radius + _num(softness, "clearing softness",
                                           "softness=2", lo=0),
                       invert=True)


# --------------------------------------------------------------------------
# Distributions
# --------------------------------------------------------------------------
def _avoid_zones(avoid):
    zones = []
    for zone in avoid or ():
        if isinstance(zone, dict):
            at = zone.get("at", zone.get("center", (0, 0)))
            radius = zone.get("radius")
            if radius is None:
                raise ScatterError(f"avoid zone {zone!r} needs a radius. "
                                   "Example: {'at': (0, 0), 'radius': 4} "
                                   "or simply (0, 0, 4).")
            x, y = _vec(at, "avoid centre", "at=(0, 0)", dims=(2, 3))[:2]
        else:
            vals = _vec(zone, "avoid zone", "(0, 0, 4)  # x, y, radius",
                        dims=(3, 4))
            x, y, radius = vals[0], vals[1], vals[-1]
        zones.append((x, y, _num(radius, "avoid radius", "(0, 0, 4)", lo=0)))
    return zones


def scatter_points(count=None, *, density=None, size=(20.0, 20.0), shape="rect",
                   center=(0, 0, 0), seed=0, min_distance=0.0, avoid=(),
                   mask=None, height=0.0, radius=None, inner_radius=0.0,
                   attempts=None, on_shortfall="error", spacing=None,
                   jitter=0.0):
    """Distribute Points on Faces, lite: seeded points on a ground shape.

    Give ``count`` or ``density`` (points per m^2).  ``shape`` is 'rect'
    (``size`` = width, depth), 'disc' / 'ring' (``radius``, ring also
    ``inner_radius``; size's first value is the diameter if radius omitted)
    or 'line' (``size`` = length, width-jitter).  ``min_distance`` gives
    Poisson-disc-like spacing, ``avoid`` keeps clear of (x, y, radius)
    zones, ``mask(x, y) -> 0..1`` thins points by probability (see
    ``noise_mask`` / ``clearing_mask``), ``height`` is a z offset or
    fn(x, y) -> z offset (terrain).  Attributes added: ``id``, ``random``,
    ``u``/``v`` (0..1 across the shape), plus ``density`` when masked.

    If spacing/mask/avoid make ``count`` unreachable within ``attempts``
    tries this raises (fix in the message) instead of silently returning
    fewer points; pass ``on_shortfall='return'`` to accept what fits.
    """
    shape_key = str(shape).strip().lower()
    shape_key = {"rectangle": "rect", "box": "rect", "plane": "rect",
                 "circle": "disc", "disk": "disc", "annulus": "ring"}.get(
                     shape_key, shape_key)
    if shape_key not in DISTRIBUTIONS:
        raise ScatterError(f"Unknown distribution shape '{shape}'."
                           f"{_suggest(shape_key, DISTRIBUTIONS)} Valid shapes: "
                           f"{', '.join(DISTRIBUTIONS)}.")
    if on_shortfall not in ("error", "return"):
        raise ScatterError(f"on_shortfall must be 'error' or 'return', got "
                           f"{on_shortfall!r}.")
    cx, cy, cz = PointCloud._pos(center)
    if _is_num(size):
        size = (float(size), float(size))
    width, depth = _vec(size, "scatter size", "size=(30, 20)", dims=(2,))
    if width <= 0 or depth <= 0:
        raise ScatterError(f"scatter size must be positive, got {size!r}. "
                           "Example: size=(30, 20).")
    outer_r = _num(radius if radius is not None else width / 2,
                   "scatter radius", "radius=10", lo=0, strict_lo=True)
    inner_r = _num(inner_radius, "ring inner_radius", "inner_radius=4", lo=0)
    if shape_key == "ring" and inner_r >= outer_r:
        raise ScatterError(f"ring inner_radius ({inner_r}) must be smaller "
                           f"than radius ({outer_r}). Example: radius=10, "
                           "inner_radius=6.")
    area = {"rect": width * depth, "line": width * max(depth, 0.0),
            "grid": width * depth, "disc": math.pi * outer_r ** 2,
            "ring": math.pi * (outer_r ** 2 - inner_r ** 2)}[shape_key]
    if count is None and density is None:
        raise ScatterError("scatter_points needs count or density. Example: "
                           "scatter_points(80, size=(30, 20), seed=7) or "
                           "scatter_points(density=0.2, size=(30, 20)).")
    if count is not None and density is not None:
        raise ScatterError("Give count OR density, not both. Example: "
                           "scatter_points(80, ...) or density=0.2.")
    if density is not None:
        density = _num(density, "density", "density=0.2", lo=0)
        count = int(round(density * area))
    count = _count(count)
    min_distance = _num(min_distance, "min_distance", "min_distance=1.5", lo=0)
    zones = _avoid_zones(avoid)
    if mask is not None and not callable(mask):
        raise ScatterError(f"mask must be fn(x, y) -> 0..1, got {mask!r}. "
                           "Try mask=noise_mask(seed=1) or "
                           "mask=clearing_mask(radius=4).")
    if not callable(height):
        height = _num(height, "height", "height=0 or height=lambda x, y: ...")
    if shape_key == "grid":
        jitter = _num(jitter, "jitter", "jitter=0.3", lo=0)
        cols = max(1, math.ceil(math.sqrt(count * width / depth))) if count else 1
        rows = max(1, math.ceil(count / cols)) if count else 1
        sp = spacing if spacing is not None else (
            width / max(cols - 1, 1), depth / max(rows - 1, 1))
        cloud = grid_points(rows=rows, cols=cols, spacing=sp,
                            center=(cx, cy, cz), jitter=jitter, seed=seed)
        pos = list(cloud.positions[:count])
        if mask is not None:
            rng_g = _rng(seed)
            pos = [q for q in pos if rng_g.random() <= min(1.0, max(0.0, float(mask(q[0], q[1]))))]
            if len(pos) < count and on_shortfall == "error":
                raise ScatterError(f"Only {len(pos)} of {count} grid points pass mask; loosen mask or on_shortfall='return'.")
        if avoid and any(math.hypot(q[0]-zx, q[1]-zy) < zr for q in pos for zx, zy, zr in zones):
            pos = [q for q in pos if not any(math.hypot(q[0]-zx, q[1]-zy) < zr for zx, zy, zr in zones)]
            if len(pos) < count and on_shortfall == "error":
                raise ScatterError(f"Only {len(pos)} of {count} grid points outside avoid zones; shrink avoid or on_shortfall='return'.")
        pos = [(x, y, cz + (height(x, y) if callable(height) else height)) for x, y, _ in pos]
        rng_g = _rng(seed)
        return PointCloud(pos, {"id": list(range(len(pos))),
            "random": [rng_g.random() for _ in pos],
            "u": [(q[0]-cx)/width+0.5 if width else 0.5 for q in pos],
            "v": [(q[1]-cy)/depth+0.5 if depth else 0.5 for q in pos]}, seed=_seed(seed))
    rng = _rng(seed)
    if attempts is None:
        attempts = max(1000, count * 300)
    attempts = _count(attempts, "attempts")

    # Rust fast path (rust_scatter): bit-identical points/attributes
    # (CPython MT19937 + same draw order), spatial-hash min_distance
    # instead of the O(n^2) scan below. Callable mask/height and
    # non-int seeds stay on the Python path; so does everything when
    # the Rust lib is unbuilt or ASHEN_RUST_SCATTER=0.
    if (count >= 512 and mask is None and not callable(height)
            and isinstance(seed, int) and not isinstance(seed, bool)
            and -(2 ** 63) <= seed < 2 ** 63):
        try:
            try:
                from . import rust_scatter as _rs
            except ImportError:
                import rust_scatter as _rs
        except ImportError:
            _rs = None
        if _rs is not None and _rs.available():
            pos, rnd, uv = _rs.scatter_arrays(
                count, shape=shape_key, size=(width, depth),
                center=(cx, cy, cz), seed=seed,
                min_distance=min_distance, avoid=zones, height=height,
                radius=outer_r, inner_radius=inner_r, attempts=attempts)
            if len(pos) < count and on_shortfall == "error":
                raise ScatterError(
                    f"Only {len(pos)} of {count} points fit in {attempts} "
                    f"tries ({shape_key}, size={size}, "
                    f"min_distance={min_distance}). Fix one: "
                    "raise size, lower count/min_distance, shrink avoid "
                    "zones, loosen the mask, raise attempts=, or pass "
                    "on_shortfall='return' to accept fewer points.")
            positions = list(map(tuple, pos.tolist()))
            return PointCloud._trusted(positions, {
                "id": list(range(len(positions))),
                "random": rnd.tolist(),
                "u": uv[:, 0].tolist(), "v": uv[:, 1].tolist(),
            }, seed=_seed(seed))

    def sample():
        if shape_key == "rect":
            u, v = rng.random(), rng.random()
            return cx + (u - 0.5) * width, cy + (v - 0.5) * depth, u, v
        if shape_key == "line":
            u = rng.random()
            return (cx + (u - 0.5) * width,
                    cy + (rng.random() - 0.5) * depth, u, 0.5)
        angle = rng.random() * math.tau
        lo_r = inner_r if shape_key == "ring" else 0.0
        r = math.sqrt(lo_r ** 2 + rng.random() * (outer_r ** 2 - lo_r ** 2))
        x, y = cx + r * math.cos(angle), cy + r * math.sin(angle)
        return x, y, 0.5 + (x - cx) / (2 * outer_r), 0.5 + (y - cy) / (2 * outer_r)

    positions, randoms, us, vs, densities = [], [], [], [], []
    tries = 0
    while len(positions) < count and tries < attempts:
        tries += 1
        x, y, u, v = sample()
        if any(math.hypot(x - zx, y - zy) < zr for zx, zy, zr in zones):
            continue
        prob = 1.0
        if mask is not None:
            prob = mask(x, y)
            if not _is_num(prob):
                raise ScatterError(f"mask must return a number 0..1, got "
                                   f"{prob!r} at ({x:.2f}, {y:.2f}).")
            prob = min(1.0, max(0.0, float(prob)))
            if rng.random() > prob:
                continue
        if min_distance and any(math.hypot(x - px, y - py) < min_distance
                                for px, py, _ in positions):
            continue
        z = cz + (height(x, y) if callable(height) else height)
        if not _is_num(z):
            raise ScatterError(f"height function must return a finite number, "
                               f"got {z!r} at ({x:.2f}, {y:.2f}).")
        positions.append((x, y, float(z)))
        randoms.append(rng.random())
        us.append(u)
        vs.append(v)
        densities.append(prob)
    if len(positions) < count and on_shortfall == "error":
        raise ScatterError(
            f"Only {len(positions)} of {count} points fit in {attempts} tries "
            f"({shape_key}, size={size}, min_distance={min_distance}). Fix one: "
            "raise size, lower count/min_distance, shrink avoid zones, loosen "
            "the mask, raise attempts=, or pass on_shortfall='return' to "
            "accept fewer points.")
    attrs = {"id": list(range(len(positions))), "random": randoms,
             "u": us, "v": vs}
    if mask is not None:
        attrs["density"] = densities
    return PointCloud(positions, attrs, seed=_seed(seed))


def grid_points(rows=3, cols=3, spacing=2.0, center=(0, 0, 0), jitter=0.0,
                seed=0, height=0.0):
    """Regular grid (centred), optionally jittered by up to ``jitter`` m."""
    rows, cols = _count(rows, "rows"), _count(cols, "cols")
    if _is_num(spacing):
        sx = sy = _num(spacing, "spacing", "spacing=2", lo=0, strict_lo=True)
    else:
        sx, sy = _vec(spacing, "spacing", "spacing=(2, 3)", dims=(2,))
        if sx <= 0 or sy <= 0:
            raise ScatterError(f"spacing must be positive, got {spacing!r}.")
    jitter = _num(jitter, "jitter", "jitter=0.3", lo=0)
    cx, cy, cz = PointCloud._pos(center)
    rng = _rng(seed)
    positions, randoms = [], []
    for r in range(rows):
        for c in range(cols):
            x = cx + (c - (cols - 1) / 2) * sx + rng.uniform(-jitter, jitter)
            y = cy + (r - (rows - 1) / 2) * sy + rng.uniform(-jitter, jitter)
            z = cz + (height(x, y) if callable(height) else
                      _num(height, "height", "height=0"))
            positions.append((x, y, float(z)))
            randoms.append(rng.random())
    return PointCloud(positions, {"id": list(range(len(positions))),
                                  "random": randoms}, seed=_seed(seed))


def ring_points(count=12, radius=5.0, center=(0, 0, 0), jitter=0.0, seed=0,
                start_angle=0.0, arc=360.0, height=0.0):
    """Points evenly around a circle (``arc`` < 360 makes a partial ring)."""
    count = _count(count)
    radius = _num(radius, "ring radius", "radius=5", lo=0, strict_lo=True)
    jitter = _num(jitter, "jitter", "jitter=0.3", lo=0)
    arc = _num(arc, "arc", "arc=180", lo=0, strict_lo=True)
    cx, cy, cz = PointCloud._pos(center)
    rng = _rng(seed)
    positions, randoms = [], []
    for i in range(count):
        frac = i / count if arc >= 360 else (i / (count - 1) if count > 1 else 0.5)
        a = math.radians(start_angle + arc * frac) \
            + rng.uniform(-jitter, jitter) / radius
        r = radius + rng.uniform(-jitter, jitter)
        x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        z = cz + (height(x, y) if callable(height) else
                  _num(height, "height", "height=0"))
        positions.append((x, y, float(z)))
        randoms.append(rng.random())
    return PointCloud(positions, {"id": list(range(count)), "random": randoms},
                      seed=_seed(seed))


def line_points(count=5, start=(-4, 0, 0), end=(4, 0, 0), jitter=0.0, seed=0):
    """Points evenly along a segment, optionally jittered sideways."""
    count = _count(count)
    jitter = _num(jitter, "jitter", "jitter=0.3", lo=0)
    a, b = PointCloud._pos(start), PointCloud._pos(end)
    rng = _rng(seed)
    positions, randoms = [], []
    for i in range(count):
        t = i / (count - 1) if count > 1 else 0.5
        positions.append(tuple(a[k] + (b[k] - a[k]) * t
                               + (rng.uniform(-jitter, jitter) if k < 2 else 0.0)
                               for k in range(3)))
        randoms.append(rng.random())
    return PointCloud(positions, {"id": list(range(count)), "random": randoms},
                      seed=_seed(seed))


# --------------------------------------------------------------------------
# Instances
# --------------------------------------------------------------------------
@dataclass
class Instance:
    """One placed copy: where, turned how much, how big, which variant."""

    position: tuple
    rotation: tuple = (0.0, 0.0, 0.0)   # degrees about x, y, z
    scale: tuple = (1.0, 1.0, 1.0)
    variant: object = "instance"
    attributes: dict = field(default_factory=dict)
    index: int = 0

    def __post_init__(self):
        self.position = PointCloud._pos(self.position)
        self.rotation = _vec(self.rotation, "instance rotation",
                             "rotation=(0, 0, 45)", dims=(3,))
        if _is_num(self.scale):
            s = _num(self.scale, "instance scale", "scale=1.2",
                     lo=0, strict_lo=True)
            self.scale = (s, s, s)
        else:
            self.scale = _vec(self.scale, "instance scale", "scale=(1, 1, 2)",
                              dims=(3,))
            if min(self.scale) <= 0:
                raise ScatterError(f"instance scale must be > 0, got "
                                   f"{self.scale!r}.")
        self.attributes = dict(self.attributes)


def _variant_map(variants, check=True):
    """Normalise variants -> (mapping_or_None, single_spec_or_None).

    A dict with a 'shape' key, or a list of such dicts (composite), is a
    single variant.  Any other dict maps variant name -> spec/composite.
    ``check=False`` skips item-dict validation (raw mesh/material specs).
    """
    if variants is None:
        return None, None
    if isinstance(variants, dict) and "shape" not in variants \
            and "mesh" not in variants:
        if not variants:
            raise ScatterError("variants dict is empty. Example: "
                               "variants={'pine': {...}, 'oak': {...}}.")
        if check:
            for name, spec in variants.items():
                _check_spec(spec, f"variant '{name}'")
        return dict(variants), None
    if check:
        _check_spec(variants, "variant")
    return None, variants


def _check_spec(spec, what):
    parts = spec if isinstance(spec, (list, tuple)) else [spec]
    if not parts or not all(isinstance(p, dict) for p in parts):
        raise ScatterError(f"{what} must be an item dict or list of item "
                           f"dicts, got {spec!r}. Example: "
                           "{'shape': 'cone', 'radius': 0.8, 'height': 2.5}.")
    for part in parts:
        if "shape" not in part:
            raise ScatterError(f"{what} part {part!r} has no 'shape'. Example: "
                               "{'shape': 'cone', 'color': 'green'}.")


def _resolve_spec(variants, variant, check=True):
    mapping, single = _variant_map(variants, check=check)
    if mapping is None:
        if single is None:
            raise ScatterError(
                "No variant spec to realize. Fix: pass variants=... here, or "
                "create the set via instance_on_points(pts, variants={...}) / "
                "forest() / rocks() so the specs travel with it.")
        return single
    if variant in mapping:
        return mapping[variant]
    if len(mapping) == 1:
        return next(iter(mapping.values()))
    raise ScatterError(f"Instance variant '{variant}' is not in variants."
                       f"{_suggest(variant, mapping)} Valid variants: "
                       f"{', '.join(map(str, mapping))}.")


@dataclass
class InstanceSet:
    """Instances plus (optionally) the variant specs that realize them."""

    instances: list = field(default_factory=list)
    variants: object = field(default=None, compare=False, repr=False)
    seed: object = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        self.instances = list(self.instances)
        for inst in self.instances:
            if not isinstance(inst, Instance):
                raise ScatterError(f"InstanceSet holds Instance objects, got "
                                   f"{inst!r}. Build one with "
                                   "instance_on_points(cloud, variants=...).")

    def __len__(self):
        return len(self.instances)

    def __iter__(self):
        return iter(self.instances)

    @property
    def positions(self):
        return [i.position for i in self.instances]

    def variant_counts(self):
        counts = {}
        for inst in self.instances:
            counts[inst.variant] = counts.get(inst.variant, 0) + 1
        return counts

    def filter(self, predicate):
        """Keep instances where fn(instance, index) is true."""
        return InstanceSet([i for n, i in enumerate(self.instances)
                            if predicate(i, n)],
                           variants=self.variants, seed=self.seed)

    def transformed(self, translate=(0, 0, 0), rotate_z=0.0, scale=1.0,
                    center=(0, 0, 0)):
        """Move/turn/resize the whole set (positions, Z rotation, scale)."""
        cloud = PointCloud(self.positions).transformed(
            translate=translate, rotate_z=rotate_z, scale=scale, center=center)
        factor = scale if _is_num(scale) else _vec(scale, "scale",
                                                   "scale=(1,1,2)", dims=(3,))
        out = []
        for inst, pos in zip(self.instances, cloud.positions):
            s = tuple(inst.scale[k] * (factor if _is_num(factor) else factor[k])
                      for k in range(3))
            out.append(Instance(pos, (inst.rotation[0], inst.rotation[1],
                                      inst.rotation[2] + rotate_z),
                                s, inst.variant, dict(inst.attributes),
                                inst.index))
        return InstanceSet(out, variants=self.variants, seed=self.seed)

    # -- realize -----------------------------------------------------------
    def to_items(self, variants=None):
        """Expand to ashen_easy item dicts (composites become several).

        Part offsets rotate with the instance's Z turn and scale with it;
        part rotation/scale combine component-wise (exact for the usual
        Z-turn + tilt case).  ``_tint`` parts take the instance ``color``
        attribute; a lone (non-composite) spec takes it too.
        """
        use = self.variants if variants is None else variants
        items = []
        for inst in self.instances:
            spec = _resolve_spec(use, inst.variant)
            composite = isinstance(spec, (list, tuple))
            parts = list(spec) if composite else [spec]
            a = math.radians(inst.rotation[2])
            cos_a, sin_a = math.cos(a), math.sin(a)
            for part in parts:
                item = {k: v for k, v in part.items() if not k.startswith("_")}
                ox, oy, oz = PointCloud._pos(part.get("at", (0, 0, 0)))
                ox, oy, oz = (ox * inst.scale[0], oy * inst.scale[1],
                              oz * inst.scale[2])
                item["at"] = (inst.position[0] + ox * cos_a - oy * sin_a,
                              inst.position[1] + ox * sin_a + oy * cos_a,
                              inst.position[2] + oz)
                base_rot = _vec(part.get("rotate", (0, 0, 0)), "part rotate",
                                "rotate=(0, 0, 45)", dims=(3,))
                item["rotate"] = tuple(base_rot[k] + inst.rotation[k]
                                       for k in range(3))
                base_scale = part.get("scale", 1.0)
                if _is_num(base_scale):
                    base_scale = (float(base_scale),) * 3
                else:
                    base_scale = _vec(base_scale, "part scale",
                                      "scale=(1, 1, 2)", dims=(3,))
                item["scale"] = tuple(base_scale[k] * inst.scale[k]
                                      for k in range(3))
                tint = part.get("_tint", not composite)
                if tint and inst.attributes.get("color") is not None:
                    item["color"] = inst.attributes["color"]
                if inst.attributes.get("material") is not None and tint:
                    item["material"] = inst.attributes["material"]
                if inst.attributes.get("shadow") is not None:
                    item["shadow"] = bool(inst.attributes["shadow"])
                items.append(item)
        return items

    def add_to_easy(self, easy, variants=None):
        """Realize into an EasyScene. Returns item dicts added (parts)."""
        if not hasattr(easy, "add_item"):
            raise ScatterError(f"add_to_easy needs an EasyScene, got {easy!r}. "
                               "Example: easy = EasyScene(); "
                               "trees.add_to_easy(easy); easy.build().")
        items = self.to_items(variants)
        for item in items:
            easy.add_item(item)
        return len(items)

    def add_to_scene(self, scene, variants=None, mesh=None, material=None,
                     casts_shadow=True):
        """Realize into a raw ashen_core Scene (shared mesh per variant).

        ``variants`` maps name -> (mesh, material) or {'mesh':, 'material':};
        or pass one ``mesh=``/``material=`` pair for every instance.
        Returns instances added.
        """
        if not hasattr(scene, "add"):
            raise ScatterError(f"add_to_scene needs an ashen_core Scene, got "
                               f"{scene!r}. For EasyScene use add_to_easy().")
        use = self.variants if variants is None else variants
        for inst in self.instances:
            if mesh is not None or material is not None:
                if mesh is None or material is None:
                    raise ScatterError("add_to_scene needs both mesh= and "
                                       "material=, or variants={name: "
                                       "(mesh, material)}.")
                m, mat = mesh, material
            else:
                spec = _resolve_spec(use, inst.variant, check=False)
                if isinstance(spec, dict) and "mesh" in spec:
                    m, mat = spec.get("mesh"), spec.get("material")
                elif isinstance(spec, (list, tuple)) and len(spec) == 2 \
                        and not isinstance(spec[0], dict):
                    m, mat = spec
                else:
                    raise ScatterError(
                        f"Variant '{inst.variant}' spec {spec!r} is an "
                        "ashen_easy item dict, not a mesh. Fix: realize with "
                        "add_to_easy(EasyScene()), or pass variants={name: "
                        "(mesh, material)} to add_to_scene.")
                if m is None or mat is None:
                    raise ScatterError(f"Variant '{inst.variant}' needs both "
                                       "a mesh and a material.")
            scene.add(m, mat, inst.position, inst.rotation, inst.scale,
                      casts_shadow=bool(inst.attributes.get("shadow",
                                                            casts_shadow)))
        return len(self.instances)

    def describe(self):
        return {"instances": len(self), "variants": self.variant_counts(),
                "seed": self.seed}

    def to_dict(self):
        return {"instances": [
            {"position": list(i.position), "rotation": list(i.rotation),
             "scale": list(i.scale), "variant": i.variant,
             "attributes": dict(i.attributes), "index": i.index}
            for i in self.instances], "seed": self.seed}

    @classmethod
    def from_dict(cls, data, variants=None):
        try:
            return cls([Instance(**{**d, "position": tuple(d["position"])})
                        for d in data["instances"]],
                       variants=variants, seed=data.get("seed"))
        except (TypeError, KeyError) as exc:
            raise ScatterError(f"Not an InstanceSet dict ({exc}). Fix: pass "
                               "the dict from instance_set.to_dict().") from exc


def _scale_draw(rng, scale):
    """scale spec -> (sx, sy, sz). Scalar fixed, (lo,hi) uniform range,
    (sx,sy,sz) fixed, or ((lo,hi),)*3 per-axis ranges."""
    if _is_num(scale):
        s = _num(scale, "instance scale", "scale=1.2", lo=0, strict_lo=True)
        return (s, s, s)
    items = list(scale) if isinstance(scale, (list, tuple)) else None
    if items is None:
        raise ScatterError(f"scale must be a number, (low, high) range, "
                           f"(sx, sy, sz) or per-axis ranges, got {scale!r}. "
                           "Example: scale=(0.8, 1.4).")
    if len(items) == 2 and all(_is_num(v) for v in items):
        lo, hi = _range(items, "instance scale", "scale=(0.8, 1.4)")
        if lo <= 0:
            raise ScatterError(f"instance scale must be > 0, got {scale!r}.")
        s = rng.uniform(lo, hi)
        return (s, s, s)
    if len(items) == 3 and all(_is_num(v) for v in items):
        vals = tuple(_num(v, "instance scale", "scale=(1, 1, 2)",
                          lo=0, strict_lo=True) for v in items)
        return vals
    if len(items) == 3:
        out = []
        for axis in items:
            lo, hi = _range(axis, "instance scale", "scale=((0.8,1.2),)*3")
            if lo <= 0:
                raise ScatterError(f"instance scale must be > 0, got {scale!r}.")
            out.append(rng.uniform(lo, hi))
        return tuple(out)
    raise ScatterError(f"scale must be a number, (low, high) range, "
                       f"(sx, sy, sz) or per-axis ranges, got {scale!r}. "
                       "Example: scale=(0.8, 1.4).")


def instance_on_points(cloud, variants=None, weights=None, seed=0,
                       scale=(0.8, 1.2), rotation_z=(0.0, 360.0), tilt=0.0):
    """Instance on Points node: one seeded instance per point.

    ``variants`` is a spec, composite list, or {name: spec} mapping picked
    by ``weights`` ({name: weight} or list aligned with the mapping).
    ``scale``: number / (low, high) / (sx, sy, sz) / per-axis ranges.
    ``rotation_z``: degrees or (low, high) range; ``tilt``: max random
    X/Y lean in degrees (or (low, high)).  Point attributes named
    ``variant``, ``scale`` and ``rotation_z`` override the random draws
    (draws still happen, so toggling an attribute never reshuffles the
    rest); every attribute is copied onto its instance.
    """
    if not isinstance(cloud, PointCloud):
        raise ScatterError(f"instance_on_points needs a PointCloud, got "
                           f"{cloud!r}. Example: pts = scatter_points(80, "
                           "seed=7); instance_on_points(pts, variants=...).")
    mapping, _single = _variant_map(variants)
    names, probs = None, None
    if mapping is not None:
        names = list(mapping)
        if weights is None:
            probs = [1.0] * len(names)
        elif isinstance(weights, dict):
            unknown = set(weights) - set(names)
            if unknown:
                raise ScatterError(f"weights name unknown variant(s) "
                                   f"{sorted(unknown)}. Valid variants: "
                                   f"{', '.join(map(str, names))}.")
            probs = [_num(weights.get(n, 0.0), f"weight '{n}'",
                          "weights={'pine': 3, 'oak': 1}", lo=0)
                     for n in names]
        elif isinstance(weights, (list, tuple)):
            if len(weights) != len(names):
                raise ScatterError(f"weights list needs {len(names)} entries "
                                   f"(one per variant {names}), got "
                                   f"{len(weights)}. Or use a dict: "
                                   "weights={'pine': 3, 'oak': 1}.")
            probs = [_num(w, "variant weight", "weights=[3, 1]", lo=0)
                     for w in weights]
        else:
            raise ScatterError(f"weights must be a dict or list, got "
                               f"{weights!r}. Example: weights={{'pine': 3}}.")
        if sum(probs) <= 0:
            raise ScatterError("At least one variant weight must be > 0. "
                               "Example: weights={'pine': 3, 'oak': 1}.")
    elif weights is not None:
        raise ScatterError("weights only apply with named variants. Fix: "
                           "variants={'pine': {...}, 'oak': {...}}, "
                           "weights={'pine': 3, 'oak': 1}.")
    tilt_lo, tilt_hi = _range(tilt, "tilt", "tilt=8", lo=0)
    rng = _rng(seed)
    instances = []
    for i, pos in enumerate(cloud.positions):
        attrs = {name: vals[i] for name, vals in cloud.attributes.items()}
        # Fixed draw order per point: variant, scale, turn, tilt x, tilt y.
        variant = "instance"
        if names is not None:
            variant = rng.choices(names, weights=probs, k=1)[0]
        drawn_scale = _scale_draw(rng, scale)
        rot_lo, rot_hi = _range(rotation_z, "rotation_z",
                                "rotation_z=(0, 360)")
        turn = rng.uniform(rot_lo, rot_hi)
        lean_x = rng.uniform(-tilt_hi, tilt_hi) if tilt_hi else 0.0
        lean_y = rng.uniform(-tilt_hi, tilt_hi) if tilt_hi else 0.0
        if tilt_lo and tilt_hi:
            lean_x = math.copysign(max(abs(lean_x), tilt_lo), lean_x or 1)
            lean_y = math.copysign(max(abs(lean_y), tilt_lo), lean_y or 1)
        if attrs.get("variant") is not None:
            variant = attrs["variant"]
            if names is not None and variant not in mapping:
                raise ScatterError(
                    f"Point {i} variant attribute '{variant}' is not in "
                    f"variants.{_suggest(variant, names)} Valid variants: "
                    f"{', '.join(map(str, names))}.")
        inst_scale = drawn_scale
        if attrs.get("scale") is not None:
            s = attrs["scale"]
            inst_scale = (float(s),) * 3 if _is_num(s) else \
                _vec(s, "scale attribute", "scale attribute 1.2 or (1,1,2)",
                     dims=(3,))
            if min(inst_scale) <= 0:
                raise ScatterError(f"Point {i} scale attribute must be > 0, "
                                   f"got {s!r}.")
        if attrs.get("rotation_z") is not None:
            turn = _num(attrs["rotation_z"], "rotation_z attribute",
                        "rotation_z attribute in degrees")
        instances.append(Instance(pos, (lean_x, lean_y, turn), inst_scale,
                                  variant, attrs, index=i))
    return InstanceSet(instances, variants=variants, seed=_seed(seed))


def scatter_instances(spec=None, count=50, seed=0, variants=None, weights=None,
                      scale=(0.8, 1.2), rotation_z=(0.0, 360.0), tilt=0.0,
                      **scatter_kwargs):
    """One call: scatter + instance. Extra kwargs go to scatter_points.

        trees = scatter_instances({"shape": "cone", "height": 3}, 60,
                                  size=(30, 20), seed=7, min_distance=1.5)
        trees.add_to_easy(easy)
    """
    cloud = scatter_points(count, seed=seed, **scatter_kwargs)
    return instance_on_points(cloud, variants=variants if variants is not None
                              else spec, weights=weights, seed=seed,
                              scale=scale, rotation_z=rotation_z, tilt=tilt)


def scatter_into(easy, spec=None, count=50, seed=0, **kwargs):
    """scatter_instances + realize into an EasyScene in one call.

    Returns the InstanceSet (inspect .variant_counts() / .positions).
    """
    result = scatter_instances(spec, count=count, seed=seed, **kwargs)
    result.add_to_easy(easy)
    return result


# --------------------------------------------------------------------------
# Presets: forest / rocks
# --------------------------------------------------------------------------
_CANOPY = ["#2e5d3a", "#3e7c4f", "#4c8a52", "#5d8a4a", "#356b45", "#6b9a4e"]
_FOREST_VARIANTS = {
    "pine": [
        {"shape": "cylinder", "radius": 0.09, "height": 1.1, "color": "brown",
         "material": "wood"},
        {"shape": "cone", "radius": 0.85, "height": 2.6, "at": [0, 0, 0.9],
         "color": "green", "_tint": True},
        {"shape": "cone", "radius": 0.58, "height": 1.9, "at": [0, 0, 2.1],
         "color": "green", "_tint": True},
    ],
    "oak": [
        {"shape": "cylinder", "radius": 0.15, "height": 1.5, "color": "brown",
         "material": "wood"},
        {"shape": "sphere", "radius": 1.05, "at": [0, 0, 1.35], "color": "sage",
         "_tint": True},
        {"shape": "sphere", "radius": 0.72, "at": [0.55, 0.2, 2.05],
         "color": "sage", "_tint": True},
    ],
    "birch": [
        {"shape": "cylinder", "radius": 0.07, "height": 1.9, "color": "cream"},
        {"shape": "cone", "radius": 0.66, "height": 2.2, "at": [0, 0, 1.6],
         "color": "#7a9a4e", "_tint": True},
    ],
}

_ROCK_VARIANTS = {
    "granite": {"shape": "sphere", "radius": 0.55, "sides": 14,
                "scale": (1.15, 0.85, 0.6), "at": [0, 0, -0.14],
                "color": "grey", "material": "stone"},
    "basalt": {"shape": "sphere", "radius": 0.5, "sides": 12,
               "scale": (0.9, 1.1, 0.75), "at": [0, 0, -0.12],
               "color": "charcoal", "material": "stone"},
    "sandstone": {"shape": "sphere", "radius": 0.6, "sides": 14,
                  "scale": (1.25, 0.9, 0.5), "at": [0, 0, -0.16],
                  "color": "sand", "material": "stone"},
}


def forest(count=70, size=(32.0, 22.0), seed=7, center=(0, 0, 0),
           clearing=4.0, min_distance=1.6, scale=(0.8, 1.5), weights=None,
           avoid=(), mask=None, height=0.0, on_shortfall="error"):
    """A seeded pine/oak/birch forest as an InstanceSet (unrealized).

    ``clearing`` keeps a tree-free circle at ``center`` (None/0 disables).
    Canopy colour varies per tree; trunks stay brown/cream.  Realize with
    ``.add_to_easy(easy)`` or use ``forest_scene()`` / ``add_forest()``.
    """
    zones = list(avoid)
    if clearing:
        cx, cy = PointCloud._pos(center)[:2]
        zones.append((cx, cy, _num(clearing, "clearing radius",
                                   "clearing=4 or clearing=None", lo=0)))
    cloud = scatter_points(count, size=size, center=center, seed=seed,
                           min_distance=min_distance, avoid=zones, mask=mask,
                           height=height, on_shortfall=on_shortfall)
    cloud = random_attribute(cloud, "color", seed=f"{seed}-canopy",
                             choices=_CANOPY)
    return instance_on_points(
        cloud, variants=_FOREST_VARIANTS, seed=seed, scale=scale,
        weights=weights or {"pine": 5, "oak": 3.5, "birch": 1.5})


_ROCK_COLORS = ["#8a8d90", "#6e7276", "#9a938a", "#7d766c",
                "#5c5f63", "#a39a8c", "#86796a", "#74797e"]


def rocks(count=40, size=(24.0, 16.0), seed=11, center=(0, 0, 0),
          clearing=None, min_distance=1.1, scale=(0.5, 1.6), weights=None,
          avoid=(), mask=None, height=0.0, on_shortfall="error",
          colors=None):
    """Seeded granite/basalt/sandstone boulders: flattened, tilted, sunk.

    Per-rock colour varies from a seeded grey/brown palette (the
    instance ``color`` attribute, applied by ``to_items``); pass
    ``colors=[...]`` for your own palette or ``colors=False`` to keep
    each variant's flat colour. Colour draws use their own seed stream,
    so toggling them never reshuffles positions/variants/scales.
    """
    zones = list(avoid)
    if clearing:
        cx, cy = PointCloud._pos(center)[:2]
        zones.append((cx, cy, _num(clearing, "clearing radius",
                                   "clearing=3 or clearing=None", lo=0)))
    cloud = scatter_points(count, size=size, center=center, seed=seed,
                           min_distance=min_distance, avoid=zones, mask=mask,
                           height=height, on_shortfall=on_shortfall)
    if colors is not False:
        palette = list(_ROCK_COLORS if colors is None else colors)
        if not palette or not all(isinstance(c, str) and c
                                  for c in palette):
            raise ScatterError(
                f"rock colors must be a non-empty list of colour names/"
                f"'#rrggbb', got {colors!r}. Example: "
                "colors=['#8a8d90', '#6e7276'] or colors=False.")
        cloud = random_attribute(cloud, "color", seed=f"{seed}-rock-color",
                                 choices=palette)
    return instance_on_points(
        cloud, variants=_ROCK_VARIANTS, seed=seed, scale=scale, tilt=16.0,
        weights=weights or {"granite": 5, "basalt": 3, "sandstone": 2})


def add_forest(easy, **forest_kwargs):
    """forest() realized into your EasyScene. Returns the InstanceSet."""
    result = forest(**forest_kwargs)
    result.add_to_easy(easy)
    return result


def add_rocks(easy, **rocks_kwargs):
    """rocks() realized into your EasyScene. Returns the InstanceSet."""
    result = rocks(**rocks_kwargs)
    result.add_to_easy(easy)
    return result


def _preset_scene(instances, size, ground, lighting, camera, distance, target):
    try:
        from .scene_easy import EasyScene
    except Exception as exc:  # pragma: no cover - package always ships it
        raise ScatterError(f"Preset scenes need ashen_easy.scene_easy ({exc}). "
                           "Fix: import from the ashen_easy package, or "
                           "realize the InstanceSet into your own EasyScene "
                           "with .add_to_easy(easy).") from exc
    width = size[0] if isinstance(size, (list, tuple)) else size
    easy = EasyScene(lighting=lighting, ground=ground,
                     ground_size=max(24.0, float(width) * 1.35))
    instances.add_to_easy(easy)
    easy.camera(camera, target=target,
                distance=distance if distance is not None
                else max(14.0, float(width) * 0.85))
    return easy.build()


def forest_scene(count=70, size=(32.0, 22.0), seed=7, lighting="morning",
                 ground="sage", camera="wide", distance=None,
                 target=(0, 0, 1.2), **forest_kwargs):
    """One call -> (Scene, Camera): a whole forest, ready to render."""
    return _preset_scene(forest(count=count, size=size, seed=seed,
                                **forest_kwargs),
                         size, ground, lighting, camera, distance, target)


def rocks_scene(count=40, size=(24.0, 16.0), seed=11, lighting="noon",
                ground="sand", camera="wide", distance=None,
                target=(0, 0, 0.4), **rocks_kwargs):
    """One call -> (Scene, Camera): a boulder field, ready to render."""
    return _preset_scene(rocks(count=count, size=size, seed=seed,
                               **rocks_kwargs),
                         size, ground, lighting, camera, distance, target)


def scatter_preset(name="forest", **kwargs):
    """Preset by name -> InstanceSet. Names: 'forest', 'rocks'."""
    key = str(name).strip().lower()
    if key == "forest":
        return forest(**kwargs)
    if key == "rocks":
        return rocks(**kwargs)
    raise ScatterError(f"Unknown scatter preset '{name}'."
                       f"{_suggest(key, SCATTER_PRESETS)} Valid presets: "
                       f"{', '.join(sorted(SCATTER_PRESETS))}.")


def preset_scatter_scene(name="forest", **kwargs):
    """Preset by name -> (Scene, Camera). Names: 'forest', 'rocks'."""
    key = str(name).strip().lower()
    if key == "forest":
        return forest_scene(**kwargs)
    if key == "rocks":
        return rocks_scene(**kwargs)
    raise ScatterError(f"Unknown scatter preset '{name}'."
                       f"{_suggest(key, SCATTER_PRESETS)} Valid presets: "
                       f"{', '.join(sorted(SCATTER_PRESETS))}.")


def cheat_sheet():
    """The whole scatter API on one screen."""
    return (
        "ashen_easy.scatter cheat sheet (metres, Z-up, seeded = repeatable)\n"
        "  pts = scatter_points(count, size=(w,d), shape='rect|disc|ring|line',\n"
        "        seed=7, min_distance=1.5, avoid=[(x,y,r)], mask=fn(x,y)->0..1,\n"
        "        height=0|fn(x,y))   # or density=per_m2 instead of count\n"
        "  grid_points(rows,cols,spacing,jitter) ring_points(count,radius)\n"
        "  line_points(count,start,end)  # all -> PointCloud(positions, attrs)\n"
        "  pts.with_attribute(name, value|list|fn(pos,i)) .filter(fn|mask)\n"
        "     .filter_attribute(name,lo,hi) .join(other) .transformed(...)\n"
        "  random_attribute/noise_attribute/distance_attribute/remap_attribute/\n"
        "  normalize_attribute/math_attribute/color_ramp_attribute(cloud, ...)\n"
        "  masks: noise_mask(seed,scale,threshold) clearing_mask(radius)\n"
        "         radial_mask(inner,outer,invert)  value_noise(x,y,seed,scale)\n"
        "  inst = instance_on_points(pts, variants={'pine':[trunk,canopy],...},\n"
        "         weights={'pine':3}, seed=7, scale=(0.8,1.4),\n"
        "         rotation_z=(0,360), tilt=8)  # attrs variant/scale/\n"
        "         rotation_z/color override draws; '_tint':True parts take color\n"
        "  inst.add_to_easy(easy) | .add_to_scene(scene, variants={n:(mesh,mat)})\n"
        "       .to_items() .variant_counts() .positions .filter(fn)\n"
        "  scatter_instances(spec,count,...) scatter_into(easy,spec,count,...)\n"
        f"  presets: {', '.join(sorted(SCATTER_PRESETS))} -> forest()/rocks(),\n"
        "           add_forest(easy)/add_rocks(easy), forest_scene()/rocks_scene()\n"
        "           scatter_preset(name) preset_scatter_scene(name)\n"
        "  breadth: halton/hex/spiral/cluster/polygon/along-path/on-surface\n"
        "    thin/sort/snap/jitter, gradient/density/smooth/path-distance\n"
        "  Errors explain their own fix; same seed = identical result."
    )


# ================================================================ breadth
# Distribution breadth: low-discrepancy, hex, cluster, polygon, surface,
# plus attribute surgery.  Seeded/deterministic like the rest.

def _cloud(cloud, what="cloud"):
    if not isinstance(cloud, PointCloud):
        raise ScatterError(f"{what} must be a PointCloud, got {cloud!r}. "
                           "Example: scatter_points(80, seed=7).")
    return cloud


def _radical_inverse(i, base):
    f, r = 1.0, 0.0
    while i:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def halton_points(count, size=(10.0, 10.0), center=(0, 0), seed=0, height=0.0):
    """Halton low-discrepancy points: even coverage, no clumps/gaps.

    ``seed`` shifts the sequence start (different set, same evenness).
    Better than random for ground cover that must not look clustered.
    """
    count = _count(count)
    w, d = _vec(size, "size", "size=(20, 12)", dims=(2,))
    cx, cy = _vec(center, "center", "center=(0, 0)", dims=(2, 3))[:2]
    start = 1 + (abs(hash(str(_seed(seed)))) % 997)
    pts = []
    for i in range(count):
        u = _radical_inverse(start + i, 2)
        v = _radical_inverse(start + i, 3)
        x, y = cx + (u - 0.5) * w, cy + (v - 0.5) * d
        z = height(x, y) if callable(height) else float(height)
        pts.append((x, y, z))
    return PointCloud(pts, {}, seed=seed)


def hex_points(spacing=1.0, size=(10.0, 10.0), center=(0, 0), jitter=0.0,
               seed=0, height=0.0):
    """Hexagonal lattice points inside a rectangle (orchards, tiles)."""
    spacing = _num(spacing, "spacing", "spacing=1.5", lo=0, strict_lo=True)
    w, d = _vec(size, "size", "size=(20, 12)", dims=(2,))
    cx, cy = _vec(center, "center", "center=(0, 0)", dims=(2, 3))[:2]
    jitter = _num(jitter, "jitter", "jitter=0.2", lo=0)
    rng = _rng(seed)
    dy = spacing * math.sqrt(3) / 2
    pts, row, y = [], 0, cy - d / 2
    while y <= cy + d / 2 + 1e-9:
        x = cx - w / 2 + (spacing / 2 if row % 2 else 0.0)
        while x <= cx + w / 2 + 1e-9:
            jx = rng.uniform(-jitter, jitter) * spacing if jitter else 0.0
            jy = rng.uniform(-jitter, jitter) * spacing if jitter else 0.0
            z = height(x, y) if callable(height) else float(height)
            pts.append((x + jx, y + jy, z))
            x += spacing
        y += dy; row += 1
    return PointCloud(pts, {}, seed=seed)


def spiral_points(count, radius=5.0, center=(0, 0), turns=None, height=0.0,
                  seed=0):
    """Phyllotaxis (golden-angle) disc: sunflowers, pinecones, crowds."""
    count = _count(count)
    radius = _num(radius, "radius", "radius=5", lo=0, strict_lo=True)
    cx, cy = _vec(center, "center", "center=(0, 0)", dims=(2, 3))[:2]
    golden = math.pi * (3 - math.sqrt(5))
    pts = []
    for i in range(count):
        r = radius * math.sqrt((i + 0.5) / max(count, 1))
        ang = golden * i if turns is None else math.tau * turns * i / max(count - 1, 1)
        x, y = cx + r * math.cos(ang), cy + r * math.sin(ang)
        z = height(x, y) if callable(height) else float(height)
        pts.append((x, y, z))
    return PointCloud(pts, {}, seed=seed)


def fibonacci_sphere_points(count, radius=1.0, center=(0, 0, 0)):
    """Even points on a sphere surface (disco balls, star shells)."""
    count = _count(count, allow_zero=False)
    radius = _num(radius, "radius", "radius=2", lo=0, strict_lo=True)
    cx, cy, cz = _vec(center, "center", "center=(0,0,2)", dims=(2, 3)) \
        if len(tuple(center)) == 3 else (*_vec(center, "center", "center=(0,0)", dims=(2,)), 0.0)
    golden = math.pi * (3 - math.sqrt(5))
    pts = []
    for i in range(count):
        z = 1 - 2 * (i + 0.5) / count
        r = math.sqrt(max(0.0, 1 - z * z))
        pts.append((cx + radius * r * math.cos(golden * i),
                    cy + radius * r * math.sin(golden * i), cz + radius * z))
    return PointCloud(pts, {})


def cluster_points(parents=12, per_cluster=8, size=(20.0, 14.0),
                   spread=1.2, seed=0, height=0.0):
    """Clustered scatter (bushes around trees): gaussian children.

    Adds ``cluster`` attribute = parent index, so variants can follow it.
    """
    parents = _count(parents, "parents", allow_zero=False)
    per_cluster = _count(per_cluster, "per_cluster", allow_zero=False)
    spread = _num(spread, "spread", "spread=1.2", lo=0, strict_lo=True)
    rng = _rng(seed)
    base = scatter_points(parents, size=size, seed=seed)
    pts, cl = [], []
    for ci, (px, py, _pz) in enumerate(base.positions):
        for _ in range(per_cluster):
            x, y = rng.gauss(px, spread), rng.gauss(py, spread)
            z = height(x, y) if callable(height) else float(height)
            pts.append((x, y, z)); cl.append(ci)
    return PointCloud(pts, {"cluster": cl}, seed=seed)


def points_in_polygon(count, polygon, seed=0, height=0.0, attempts=None):
    """Uniform points inside a 2D polygon (rejection, seeded).

    Raises if the polygon is so thin the attempts run out -- fix is a
    bigger polygon or more attempts, stated in the message.
    """
    count = _count(count)
    poly = [_vec(p, "polygon point", "(x, y)", dims=(2, 3))[:2] for p in polygon]
    if len(poly) < 3:
        raise ScatterError("points_in_polygon needs a polygon of >= 3 points")
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    def inside(x, y):
        c = False
        for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                c = not c
        return c
    rng = _rng(seed)
    limit = attempts or max(1000, count * 200)
    pts = []
    for _ in range(limit):
        if len(pts) >= count:
            break
        x = rng.uniform(min(xs), max(xs)); y = rng.uniform(min(ys), max(ys))
        if inside(x, y):
            z = height(x, y) if callable(height) else float(height)
            pts.append((x, y, z))
    if len(pts) < count:
        raise ScatterError(f"points_in_polygon found {len(pts)}/{count} in "
                           f"{limit} attempts; polygon may be degenerate -- "
                           "widen it or pass attempts=100000")
    return PointCloud(pts, {}, seed=seed)


def points_along_polyline(points, spacing=None, count=None, jitter=0.0,
                          seed=0, closed=False):
    """Points along a path (fence posts, lamps): spacing m or count.

    Adds ``tangent_degrees`` + ``distance`` attributes for orientation.
    """
    pts = [PointCloud._pos(p) for p in points]
    if len(pts) < 2:
        raise ScatterError("points_along_polyline needs >= 2 path points")
    seq = pts + [pts[0]] if closed else pts
    dists = [0.0]
    for a, b in zip(seq, seq[1:]):
        dists.append(dists[-1] + math.dist(a, b))
    total = dists[-1]
    if total <= 0:
        raise ScatterError("points_along_polyline: path has zero length")
    if (spacing is None) == (count is None):
        raise ScatterError("give exactly one of spacing= / count=")
    if spacing is not None:
        spacing = _num(spacing, "spacing", "spacing=2", lo=0, strict_lo=True)
        marks = [spacing * i for i in range(int(total // spacing) + 1)]
        if not closed and total - marks[-1] > 1e-9:
            marks.append(total)
    else:
        count = _count(count, allow_zero=False)
        marks = [total * i / count if closed else
                 total * i / max(count - 1, 1) for i in range(count)]
    rng = _rng(seed)
    jitter = _num(jitter, "jitter", "jitter=0.1", lo=0)
    import bisect
    out, tang, dist = [], [], []
    for d in marks:
        j = min(max(bisect.bisect_right(dists, d), 1), len(seq) - 1)
        span = dists[j] - dists[j - 1] or 1.0
        f = (d - dists[j - 1]) / span
        p = tuple(seq[j - 1][k] + f * (seq[j][k] - seq[j - 1][k])
                  for k in range(3))
        if jitter:
            p = (p[0] + rng.uniform(-jitter, jitter),
                 p[1] + rng.uniform(-jitter, jitter), p[2])
        out.append(p)
        tang.append(math.degrees(math.atan2(seq[j][1] - seq[j - 1][1],
                                            seq[j][0] - seq[j - 1][0])))
        dist.append(d)
    return PointCloud(out, {"tangent_degrees": tang, "distance": dist},
                      seed=seed)


def points_on_surface(count, vertices, faces, seed=0):
    """Area-weighted points on a triangle mesh surface.

    Duck-typed: any vertices [(x,y,z)] + faces [(i,j,k,...)].  Adds
    ``normal`` attribute (face normal per point) for alignment.
    """
    count = _count(count)
    verts = [PointCloud._pos(v) for v in vertices]
    tris = []
    for face in faces:
        for k in range(1, len(face) - 1):
            tris.append((face[0], face[k], face[k + 1]))
    if not tris:
        raise ScatterError("points_on_surface needs at least one face")
    areas, normals = [], []
    for a, b, c in tris:
        pa, pb, pc = verts[a], verts[b], verts[c]
        u = tuple(pb[i] - pa[i] for i in range(3))
        v = tuple(pc[i] - pa[i] for i in range(3))
        n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
             u[0] * v[1] - u[1] * v[0])
        ln = math.sqrt(sum(x * x for x in n))
        areas.append(ln / 2)
        normals.append(tuple(x / ln for x in n) if ln else (0.0, 0.0, 1.0))
    total = sum(areas)
    if total <= 0:
        raise ScatterError("points_on_surface: mesh faces have zero area")
    rng = _rng(seed)
    import bisect
    cum, s = [], 0.0
    for a in areas:
        s += a; cum.append(s)
    pts, nrms = [], []
    for _ in range(count):
        ti = min(bisect.bisect_left(cum, rng.random() * total), len(tris) - 1)
        a, b, c = (verts[i] for i in tris[ti])
        r1, r2 = math.sqrt(rng.random()), rng.random()
        w = (1 - r1, r1 * (1 - r2), r1 * r2)
        pts.append(tuple(w[0] * a[k] + w[1] * b[k] + w[2] * c[k]
                         for k in range(3)))
        nrms.append(normals[ti])
    return PointCloud(pts, {"normal": nrms}, seed=seed)


def jitter_points(cloud, amount=0.2, seed=0, axes="xy"):
    """Random offset per point (break up grids); amount in metres."""
    _cloud(cloud)
    amount = _num(amount, "amount", "amount=0.2", lo=0)
    rng = _rng(seed)
    idx = [ "xyz".index(a) for a in axes if a in "xyz"]
    if not idx:
        raise ScatterError(f"axes must contain x/y/z, got {axes!r}")
    pts = []
    for p in cloud.positions:
        q = list(p)
        for i in idx:
            q[i] += rng.uniform(-amount, amount)
        pts.append(tuple(q))
    return PointCloud(pts, {k: list(v) for k, v in cloud.attributes.items()},
                      seed=cloud.seed)


def snap_points(cloud, step=0.5):
    """Snap positions to a grid step (voxel-ish placement)."""
    _cloud(cloud)
    step = _num(step, "step", "step=0.5", lo=0, strict_lo=True)
    pts = [tuple(round(c / step) * step for c in p) for p in cloud.positions]
    return PointCloud(pts, {k: list(v) for k, v in cloud.attributes.items()},
                      seed=cloud.seed)


def thin_points(cloud, min_distance, seed=0):
    """Greedy Poisson thinning: drop points closer than min_distance.

    Seeded shuffle first, so which points survive is repeatable but not
    biased toward the head of the list.  Grid-accelerated.
    """
    _cloud(cloud)
    md = _num(min_distance, "min_distance", "min_distance=1.5", lo=0,
              strict_lo=True)
    order = list(range(len(cloud)))
    _rng(seed).shuffle(order)
    grid, keep = {}, []
    for i in order:
        p = cloud.positions[i]
        cell = (math.floor(p[0] / md), math.floor(p[1] / md),
                math.floor(p[2] / md))
        clash = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for q in grid.get((cell[0] + dx, cell[1] + dy,
                                       cell[2] + dz), ()):
                        if math.dist(p, q) < md:
                            clash = True; break
        if not clash:
            grid.setdefault(cell, []).append(p)
            keep.append(i)
    keep.sort()
    return PointCloud([cloud.positions[i] for i in keep],
                      {k: [v[i] for i in keep]
                       for k, v in cloud.attributes.items()},
                      seed=cloud.seed)


def sort_points(cloud, by="x", reverse=False):
    """Sort points (and attributes together) by axis or attribute name."""
    _cloud(cloud)
    if by in "xyz" and len(by) == 1:
        key = lambda i: cloud.positions[i]["xyz".index(by)]
    elif by in cloud.attributes:
        key = lambda i: cloud.attributes[by][i]
    else:
        raise ScatterError(f"sort by must be x/y/z or an attribute, got {by!r}; "
                           f"attributes: {sorted(cloud.attributes)}")
    order = sorted(range(len(cloud)), key=key, reverse=bool(reverse))
    return PointCloud([cloud.positions[i] for i in order],
                      {k: [v[i] for i in order]
                       for k, v in cloud.attributes.items()},
                      seed=cloud.seed)


def attribute_stats(cloud, name):
    """{count,min,max,mean,median,stdev} of a numeric attribute."""
    vals = sorted(float(v) for v in _cloud(cloud).attribute(name))
    if not vals:
        raise ScatterError(f"attribute '{name}' is empty")
    mean = sum(vals) / len(vals)
    mid = len(vals) // 2
    median = vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    return {"count": len(vals), "min": vals[0], "max": vals[-1],
            "mean": mean, "median": median, "stdev": math.sqrt(var)}


def clamp_attribute(cloud, name, lo=None, hi=None, out=None):
    _cloud(cloud)
    vals = cloud.attribute(name)
    return cloud.with_attribute(out or name, [
        min(max(float(v), lo) if lo is not None else float(v),
            hi) if hi is not None else
        (max(float(v), lo) if lo is not None else float(v)) for v in vals])


def gradient_attribute(cloud, name="gradient", direction=(1, 0, 0),
                       low=0.0, high=1.0):
    """Attribute ramping along a direction across the cloud bounds."""
    _cloud(cloud)
    d = _vec(direction, "direction", "direction=(1,0,0)", dims=(2, 3))
    d = d + (0.0,) * (3 - len(d))
    ln = math.sqrt(sum(x * x for x in d))
    if ln == 0:
        raise ScatterError("gradient direction must be non-zero")
    d = tuple(x / ln for x in d)
    proj = [sum(p[i] * d[i] for i in range(3)) for p in cloud.positions]
    lo, hi = min(proj), max(proj)
    span = (hi - lo) or 1.0
    return cloud.with_attribute(name, [low + (high - low) * (p - lo) / span
                                       for p in proj])


def _knn(cloud, k):
    """Indices+distances of k nearest neighbours per point (O(n^2), capped)."""
    n = len(cloud)
    if n > 4000:
        raise ScatterError(f"kNN attribute ops cap at 4000 points (got {n}); "
                           "thin_points first or split the cloud")
    out = []
    for i, p in enumerate(cloud.positions):
        ds = sorted((math.dist(p, q), j) for j, q in enumerate(cloud.positions)
                    if j != i)
        out.append(ds[:k])
    return out


def nearest_distance_attribute(cloud, name="nearest_distance"):
    """Distance to the nearest other point (crowding measure)."""
    _cloud(cloud)
    if len(cloud) < 2:
        raise ScatterError("nearest_distance needs at least 2 points")
    return cloud.with_attribute(name, [d[0][0] for d in _knn(cloud, 1)])


def density_attribute(cloud, name="density", k=6):
    """Local density ~ 1/(mean distance to k neighbours)^2."""
    _cloud(cloud)
    k = _count(k, "k", allow_zero=False)
    vals = []
    for ds in _knn(cloud, k):
        mean = sum(d for d, _j in ds) / max(len(ds), 1)
        vals.append(1.0 / (mean * mean) if mean > 0 else 0.0)
    return cloud.with_attribute(name, vals)


def smooth_attribute(cloud, name, k=6, factor=0.5, out=None):
    """Blur an attribute toward its k neighbours' mean (factor 0..1)."""
    _cloud(cloud)
    factor = _num(factor, "factor", "factor=0.5", lo=0, hi=1)
    vals = [float(v) for v in cloud.attribute(name)]
    smoothed = []
    for i, ds in enumerate(_knn(cloud, _count(k, "k", allow_zero=False))):
        mean = sum(vals[j] for _d, j in ds) / max(len(ds), 1)
        smoothed.append(vals[i] * (1 - factor) + mean * factor)
    return cloud.with_attribute(out or name, smoothed)


def checker_mask(cell=2.0, invert=False):
    """Mask fn(x,y)->0/1 in a checkerboard (mown stripes' cousin)."""
    cell = _num(cell, "cell", "cell=2", lo=0, strict_lo=True)
    def mask(x, y):
        v = (math.floor(x / cell) + math.floor(y / cell)) % 2
        return float(1 - v if invert else v)
    return mask


def stripe_mask(width=2.0, angle_degrees=0.0, duty=0.5):
    """Mask fn: parallel stripes, ``duty`` fraction kept."""
    width = _num(width, "width", "width=2", lo=0, strict_lo=True)
    duty = _num(duty, "duty", "duty=0.5", lo=0, hi=1)
    a = math.radians(_num(angle_degrees, "angle_degrees", "angle_degrees=30"))
    ca, sa = math.cos(a), math.sin(a)
    return lambda x, y: 1.0 if ((x * ca + y * sa) % width) / width < duty else 0.0


def polygon_mask(polygon, softness=0.0):
    """Mask fn: 1 inside polygon, 0 outside (softness = edge fade m)."""
    poly = [_vec(p, "polygon point", "(x, y)", dims=(2, 3))[:2] for p in polygon]
    if len(poly) < 3:
        raise ScatterError("polygon_mask needs >= 3 polygon points")
    softness = _num(softness, "softness", "softness=1", lo=0)
    def mask(x, y):
        c = False
        for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                c = not c
        if not softness:
            return 1.0 if c else 0.0
        # distance to nearest edge for the fade
        best = 1e18
        for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
            dx, dy = x2 - x1, y2 - y1
            t = 0.0 if dx == dy == 0 else max(0.0, min(1.0,
                ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)))
            best = min(best, math.hypot(x - (x1 + t * dx), y - (y1 + t * dy)))
        return _smoothstep(-softness, softness, best if c else -best)
    return mask


def path_distance_attribute(cloud, path, name="path_distance"):
    """Distance from each point to a 2D/3D polyline path (roads/rivers)."""
    _cloud(cloud)
    pts = [PointCloud._pos(p) for p in path]
    if len(pts) < 2:
        raise ScatterError("path needs >= 2 points")
    vals = []
    for p in cloud.positions:
        best = 1e18
        for a, b in zip(pts, pts[1:]):
            ab = tuple(b[i] - a[i] for i in range(3))
            denom = sum(x * x for x in ab) or 1.0
            t = max(0.0, min(1.0, sum((p[i] - a[i]) * ab[i]
                                      for i in range(3)) / denom))
            q = tuple(a[i] + t * ab[i] for i in range(3))
            best = min(best, math.dist(p, q))
        vals.append(best)
    return cloud.with_attribute(name, vals)


def breadth_selftest():
    """Embedded proof: distributions + attribute ops, numerically."""
    checks = []
    def ok(name, cond):
        checks.append(name)
        if not cond:
            raise ScatterError(f"breadth_selftest failed: {name}")
    h = halton_points(200, size=(10, 10), seed=3)
    ok("halton", len(h) == 200 and h.positions == halton_points(200, size=(10, 10), seed=3).positions)
    ok("halton_even", len(thin_points(h, 0.3)) > 150)
    ok("hex", len(hex_points(1.0, (4, 4))) >= 20)
    sp = spiral_points(100, radius=5)
    ok("spiral", max(math.hypot(p[0], p[1]) for p in sp.positions) <= 5.0)
    sph = fibonacci_sphere_points(50, radius=2, center=(0, 0, 1))
    ok("sphere", all(abs(math.dist(p, (0, 0, 1)) - 2) < 1e-9 for p in sph.positions))
    cl = cluster_points(5, 10, seed=1)
    ok("cluster", len(cl) == 50 and set(cl.attributes["cluster"]) == set(range(5)))
    tri = points_in_polygon(100, [(0, 0), (10, 0), (0, 10)], seed=2)
    ok("polygon", all(p[0] + p[1] <= 10 + 1e-9 for p in tri.positions))
    path = points_along_polyline([(0, 0), (10, 0), (10, 10)], spacing=2)
    ok("along_path", len(path) == 11 and path.attributes["distance"][-1] == 20.0)
    surf = points_on_surface(200, [(0, 0, 0), (2, 0, 0), (0, 2, 0), (2, 2, 0)],
                             [(0, 1, 2), (1, 3, 2)], seed=4)
    ok("surface", all(abs(p[2]) < 1e-9 for p in surf.positions)
       and all(n == (0.0, 0.0, 1.0) for n in surf.attributes["normal"]))
    grid = grid_points(10, 10, spacing=1.0)
    snapped = snap_points(jitter_points(grid, 0.1, seed=1), 0.5)
    ok("jitter_snap", all(abs(c * 2 - round(c * 2)) < 1e-9
                          for p in snapped.positions for c in p))
    ok("thin", len(thin_points(grid, 2.1)) < 30)
    ok("sort", sort_points(grid, "x").positions[0][0] <= sort_points(grid, "x").positions[-1][0])
    g = gradient_attribute(grid)
    st = attribute_stats(g, "gradient")
    ok("gradient_stats", st["min"] == 0.0 and st["max"] == 1.0 and abs(st["mean"] - 0.5) < 0.05)
    ok("clamp", max(clamp_attribute(g, "gradient", hi=0.5).attributes["gradient"]) == 0.5)
    nd = nearest_distance_attribute(grid)
    ok("nearest", all(abs(v - 1.0) < 1e-9 for v in nd.attributes["nearest_distance"]))
    ok("density", all(v > 0 for v in density_attribute(grid).attributes["density"]))
    noisy = random_attribute(grid, "n", seed=5)
    sm = smooth_attribute(noisy, "n", factor=1.0)
    ok("smooth", attribute_stats(sm, "n")["stdev"] < attribute_stats(noisy, "n")["stdev"])
    ok("masks", checker_mask(1)(0.5, 0.5) == 0.0 and stripe_mask(2)(0.5, 0) == 1.0
       and polygon_mask([(0, 0), (4, 0), (4, 4), (0, 4)])(2, 2) == 1.0)
    pd = path_distance_attribute(grid, [(0, -5), (0, 15)])
    ok("path_distance", min(pd.attributes["path_distance"]) >= 0)
    return {"module": "scatter", "checks": len(checks), "passed": checks}


__all__ += ["halton_points", "hex_points", "spiral_points",
            "fibonacci_sphere_points", "cluster_points", "points_in_polygon",
            "points_along_polyline", "points_on_surface", "jitter_points",
            "snap_points", "thin_points", "sort_points", "attribute_stats",
            "clamp_attribute", "gradient_attribute",
            "nearest_distance_attribute", "density_attribute",
            "smooth_attribute", "checker_mask", "stripe_mask",
            "polygon_mask", "path_distance_attribute", "breadth_selftest"]


# ---- wave25: terrain masks + particle instancing -------------------------
def slope_mask(height_fn, max_slope_degrees=30.0, min_slope_degrees=0.0,
               softness_degrees=5.0, epsilon=0.05):
    """mask(x,y)->0..1 keeping terrain whose slope is in [min,max] degrees.

    Slope from the numeric gradient of ``height_fn(x,y)->z``; soft edges
    fade over ``softness_degrees`` so density thins, not cliffs.
    Use: scatter_points(..., height=terrain, mask=slope_mask(terrain, 25))
    """
    if not callable(height_fn):
        raise ScatterError(f"slope_mask needs height_fn(x,y)->z, got {height_fn!r}.")
    lo = _num(min_slope_degrees, "min_slope_degrees", "min_slope_degrees=0", lo=0)
    hi = _num(max_slope_degrees, "max_slope_degrees", "max_slope_degrees=30", lo=0)
    if hi < lo:
        raise ScatterError(f"max_slope_degrees {hi} < min {lo}; swap them.")
    soft = max(_num(softness_degrees, "softness_degrees", "softness_degrees=5", lo=0), 1e-6)
    eps = _num(epsilon, "epsilon", "epsilon=0.05", lo=0, strict_lo=True)
    def mask(x, y):
        gx = (height_fn(x + eps, y) - height_fn(x - eps, y)) / (2 * eps)
        gy = (height_fn(x, y + eps) - height_fn(x, y - eps)) / (2 * eps)
        deg = math.degrees(math.atan(math.hypot(gx, gy)))
        return _smoothstep(lo - soft, lo + soft, deg) * (1.0 - _smoothstep(hi - soft, hi + soft, deg)) if lo > 0 else 1.0 - _smoothstep(hi - soft, hi + soft, deg)
    mask.slope_degrees = lambda x, y: math.degrees(math.atan(math.hypot(
        (height_fn(x + eps, y) - height_fn(x - eps, y)) / (2 * eps),
        (height_fn(x, y + eps) - height_fn(x, y - eps)) / (2 * eps))))
    return mask


def height_mask(height_fn, low=None, high=None, softness=0.5):
    """mask(x,y)->0..1 keeping terrain height within [low, high]."""
    if not callable(height_fn):
        raise ScatterError(f"height_mask needs height_fn(x,y)->z, got {height_fn!r}.")
    soft = max(_num(softness, "softness", "softness=0.5", lo=0), 1e-6)
    def mask(x, y):
        z = float(height_fn(x, y)); w = 1.0
        if low is not None:
            w *= _smoothstep(low - soft, low + soft, z)
        if high is not None:
            w *= 1.0 - _smoothstep(high - soft, high + soft, z)
        return w
    return mask


def instance_on_particles(particles, variants=None, seed=0,
                          color_stops=((0.0, "#ffffff"), (0.5, "#ffb347"), (1.0, "#555555")),
                          scale_by_age=(1.0, 0.4)):
    """Instance on particle points with age/scale/color attributes wired.

    ``particles``: dicts/objects with position (or pos), age, lifetime
    (or age_frac), optional scale/velocity. Age fraction drives the
    ``color`` ramp attribute and ``scale`` attribute, both consumed by
    instance_on_points/to_items (per-instance colour + size), and age/
    age_frac/velocity ride on each instance. Realize via .to_items()/
    .add_to_easy()/.add_to_scene() like any InstanceSet.
    """
    pos, ages, fracs, scales, vels = [], [], [], [], []
    for i, p in enumerate(particles):
        get = (lambda k, d=None: p.get(k, d)) if isinstance(p, dict) else (lambda k, d=None: getattr(p, k, d))
        xyz = get("position", get("pos"))
        if xyz is None:
            raise ScatterError(f"particle {i} has no position; give {{'position':(x,y,z),'age':0.2,'lifetime':1}}.")
        age = float(get("age", 0.0)); life = float(get("lifetime", get("life", 1.0)) or 1.0)
        frac = get("age_frac")
        frac = min(1.0, max(0.0, float(frac))) if frac is not None else min(1.0, max(0.0, age / life if life > 0 else 1.0))
        base = float(get("scale", 1.0))
        s0, s1 = scale_by_age
        pos.append(PointCloud._pos(xyz)); ages.append(age); fracs.append(frac)
        scales.append(base * (s0 + (s1 - s0) * frac))
        v = get("velocity", (0, 0, 0)); vels.append(tuple(float(c) for c in v))
    cloud = PointCloud(pos, {"age": ages, "age_frac": fracs, "scale": scales,
                             "velocity": vels, "id": list(range(len(pos)))})
    if color_stops:
        cloud = color_ramp_attribute(cloud, "age_frac", list(color_stops), out="color")
    return instance_on_points(cloud, variants=variants, seed=seed, rotation_z=0.0)


def trail_ribbons(trails, width=0.05, up=(0, 0, 1)):
    """Particle trails -> ribbon mesh dict {vertices, faces, widths}.

    Each trail is a point list (oldest..newest); width tapers to 0 at
    the tail. Side vector = normalize(cross(direction, up)) with a
    fallback axis for vertical trails, so ribbons never degenerate.
    """
    w = _num(width, "trail width", "width=0.05", lo=0, strict_lo=True)
    verts, faces = [], []
    for trail in trails:
        pts = [PointCloud._pos(q) for q in trail]
        if len(pts) < 2:
            continue
        base = len(verts)
        for i, q in enumerate(pts):
            a = pts[max(i - 1, 0)]; b = pts[min(i + 1, len(pts) - 1)]
            d = tuple(b[k] - a[k] for k in range(3))
            side = (d[1]*up[2]-d[2]*up[1], d[2]*up[0]-d[0]*up[2], d[0]*up[1]-d[1]*up[0])
            n = math.sqrt(sum(c*c for c in side))
            if n < 1e-9:
                side, n = (1.0, 0.0, 0.0), 1.0
            taper = w * (i / (len(pts) - 1)) if len(pts) > 1 else w
            verts.append(tuple(q[k] + side[k]/n*taper/2 for k in range(3)))
            verts.append(tuple(q[k] - side[k]/n*taper/2 for k in range(3)))
        for i in range(len(pts) - 1):
            faces.append((base+2*i, base+2*i+1, base+2*i+3, base+2*i+2))
    return {"vertices": verts, "faces": faces, "trails": len(trails)}


__all__ += ["slope_mask", "height_mask", "instance_on_particles", "trail_ribbons"]
