"""ashen_easy.object_animation -- Blender object-animation gaps (wave26).

``animation.ObjectTransformAnimation`` covers location / Euler rotation /
scale keyframes only.  This additive module covers the rest of Blender's
object transform animation that was missing (audited wave26):

* delta transforms (``delta_location`` / ``delta_rotation_euler`` /
  ``delta_scale``) composed on top of the base transform, as Blender's
  ``matrix_basis`` does;
* rotation modes: Euler XYZ (shortest-arc per axis), quaternion
  (slerp, shortest path -- no gimbal flip), axis-angle;
* ``hide_render`` / ``hide_viewport`` stepped (hold) keying;
* custom-property scalar keying (``obj["charge"]`` style);
* ``matrix_basis(t)`` / ``matrix_world(t, parent)`` 4x4 composition
  (T * R * S, R = Rz*Ry*Rx, degrees);
* ``apply(obj, t)`` onto a duck-typed object;
* exact ``to_dict`` / ``from_dict`` round-trip (the old class had no
  serialization at all).

    anim = ObjectAnimation("Hero", rotation_mode="quaternion")
    anim.key_location(0, (0, 0, 0)).key_location(2, (4, 0, 1))
    anim.key_rotation_quaternion(0, (1, 0, 0, 0))
    anim.key_rotation_quaternion(2, (0.7071, 0, 0, 0.7071))
    anim.key_delta_location(0, (0, 0, 0.5))
    anim.key_hide_render(1.0, True)
    anim.sample(1.0)["location"]      # base + delta composed
    anim.matrix_basis(1.0)            # 4x4 tuple-of-rows

Times in seconds; easing sits on the segment's starting key (same
convention as ``animation.Track``).  Stdlib only (reuses ``animation.Track`` easing).
Honest limits: no parent-inverse / constraint stack evaluation here
(that is ``constraints.py`` / ``rigging.py``), no shape-key or
material-node keying, Euler order is XYZ only.
"""
from __future__ import annotations

import math
from typing import Any, Optional

try:
    from .animation import Track, _finite, _point3, get_easing
except ImportError:  # flat import
    from animation import Track, _finite, _point3, get_easing  # type: ignore

__all__ = ["ObjectAnimation", "euler_to_quaternion",
           "quaternion_to_euler", "quaternion_slerp", "describe",
           "cheat_sheet"]

ROTATION_MODES = ("euler", "quaternion", "axis_angle")
_REST = {"location": (0.0, 0.0, 0.0), "delta_location": (0.0, 0.0, 0.0),
         "scale": (1.0, 1.0, 1.0), "delta_scale": (1.0, 1.0, 1.0)}


# ------------------------------------------------------------- quaternions
def _qnorm(q):
    n = math.sqrt(sum(c * c for c in q))
    if n == 0:
        raise ValueError("zero quaternion is not a rotation")
    return tuple(c / n for c in q)


def euler_to_quaternion(euler_deg):
    """XYZ Euler degrees -> (w, x, y, z), R = Rz*Ry*Rx."""
    x, y, z = (math.radians(v) / 2 for v in euler_deg)
    cx, sx, cy, sy, cz, sz = (math.cos(x), math.sin(x), math.cos(y),
                              math.sin(y), math.cos(z), math.sin(z))
    return _qnorm((cz * cy * cx + sz * sy * sx,
                   cz * cy * sx - sz * sy * cx,
                   cz * sy * cx + sz * cy * sx,
                   sz * cy * cx - cz * sy * sx))


def quaternion_to_euler(q):
    """(w, x, y, z) -> XYZ Euler degrees (R = Rz*Ry*Rx)."""
    w, x, y, z = _qnorm(q)
    siny = max(-1.0, min(1.0, 2 * (w * y - z * x)))
    return (math.degrees(math.atan2(2 * (w * x + y * z),
                                    1 - 2 * (x * x + y * y))),
            math.degrees(math.asin(siny)),
            math.degrees(math.atan2(2 * (w * z + x * y),
                                    1 - 2 * (y * y + z * z))))


def quaternion_slerp(a, b, t):
    """Shortest-path slerp between (w,x,y,z) quaternions."""
    a, b = _qnorm(a), _qnorm(b)
    dot = sum(p * q for p, q in zip(a, b))
    if dot < 0:                      # shortest arc, no long way round
        b, dot = tuple(-c for c in b), -dot
    if dot > 0.9995:                 # near-parallel: nlerp is exact enough
        return _qnorm(tuple(p + t * (q - p) for p, q in zip(a, b)))
    theta = math.acos(max(-1.0, min(1.0, dot)))
    s = math.sin(theta)
    wa, wb = math.sin((1 - t) * theta) / s, math.sin(t * theta) / s
    return tuple(wa * p + wb * q for p, q in zip(a, b))


def _axis_angle_to_quaternion(axis, angle_deg):
    n = math.sqrt(sum(c * c for c in axis))
    if n == 0:
        raise ValueError("axis_angle axis must be non-zero")
    half = math.radians(angle_deg) / 2
    s = math.sin(half) / n
    return (math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s)


def _quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def _mat_mul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(4))
                       for j in range(4)) for i in range(4))


class _Keyed:
    """Sorted (time, value, easing) keys with eased segment sampling."""

    def __init__(self):
        self.keys: list = []

    def add(self, time, value, easing="linear"):
        time = _finite(time, "time")
        get_easing(easing)           # validate now, not at sample time
        self.keys = [k for k in self.keys if k[0] != time]
        self.keys.append((time, value, easing))
        self.keys.sort(key=lambda k: k[0])
        return self

    @property
    def end(self):
        return self.keys[-1][0] if self.keys else 0.0

    def segment(self, t):
        """(a_key, b_key, eased_u) or None when empty; clamps outside."""
        if not self.keys:
            return None
        if t <= self.keys[0][0]:
            return self.keys[0], self.keys[0], 0.0
        if t >= self.keys[-1][0]:
            return self.keys[-1], self.keys[-1], 0.0
        for a, b in zip(self.keys, self.keys[1:]):
            if a[0] <= t <= b[0]:
                u = (t - a[0]) / (b[0] - a[0])
                return a, b, get_easing(a[2])(u)
        raise AssertionError("unreachable")  # pragma: no cover


class ObjectAnimation:
    """Full Blender-style object transform animation for one object."""

    def __init__(self, name="object", rotation_mode="euler"):
        if rotation_mode not in ROTATION_MODES:
            raise ValueError(f"rotation_mode must be one of "
                             f"{ROTATION_MODES}, got {rotation_mode!r}")
        self.name = str(name)
        self.rotation_mode = rotation_mode
        self._vec = {k: _Keyed() for k in
                     ("location", "scale", "delta_location", "delta_scale")}
        self._euler = [_Keyed() for _ in range(3)]
        self._delta_euler = [_Keyed() for _ in range(3)]
        self._quat = _Keyed()
        self._axis_angle = _Keyed()
        self._hide = {"hide_render": _Keyed(), "hide_viewport": _Keyed()}
        self._custom: dict[str, _Keyed] = {}

    # ---------------------------------------------------------- keying
    def _key_vec(self, channel, time, value, easing):
        value = _point3(value, channel)
        if "scale" in channel and any(v == 0 for v in value):
            raise ValueError(f"{channel} components must be non-zero")
        self._vec[channel].add(time, value, easing)
        return self

    def key_location(self, time, value, easing="linear"):
        return self._key_vec("location", time, value, easing)

    def key_scale(self, time, value, easing="linear"):
        if isinstance(value, (int, float)):
            value = (value, value, value)
        return self._key_vec("scale", time, value, easing)

    def key_delta_location(self, time, value, easing="linear"):
        return self._key_vec("delta_location", time, value, easing)

    def key_delta_scale(self, time, value, easing="linear"):
        if isinstance(value, (int, float)):
            value = (value, value, value)
        return self._key_vec("delta_scale", time, value, easing)

    def _key_euler(self, tracks, time, value, easing, what):
        value = _point3(value, what)
        for axis in range(3):
            tracks[axis].add(time, value[axis], easing)
        return self

    def key_rotation_euler(self, time, value, easing="linear"):
        return self._key_euler(self._euler, time, value, easing,
                               "rotation_euler (degrees)")

    def key_delta_rotation_euler(self, time, value, easing="linear"):
        return self._key_euler(self._delta_euler, time, value, easing,
                               "delta_rotation_euler (degrees)")

    def key_rotation_quaternion(self, time, value, easing="linear"):
        q = tuple(_finite(c, "quaternion component") for c in value)
        if len(q) != 4:
            raise ValueError(f"quaternion is (w,x,y,z), got {value!r}")
        self._quat.add(time, _qnorm(q), easing)
        return self

    def key_rotation_axis_angle(self, time, axis, angle_deg,
                                easing="linear"):
        axis = _point3(axis, "axis")
        _axis_angle_to_quaternion(axis, _finite(angle_deg, "angle_deg"))
        self._axis_angle.add(time, (axis, float(angle_deg)), easing)
        return self

    def key_hide_render(self, time, hidden=True):
        self._hide["hide_render"].add(time, bool(hidden), "hold")
        return self

    def key_hide_viewport(self, time, hidden=True):
        self._hide["hide_viewport"].add(time, bool(hidden), "hold")
        return self

    def key_custom(self, prop, time, value, easing="linear"):
        self._custom.setdefault(str(prop), _Keyed()).add(
            time, _finite(value, f"custom property {prop!r}"), easing)
        return self

    # Blender-flavoured aliases.
    keyframe_location = key_location
    keyframe_scale = key_scale
    keyframe_rotation_euler = key_rotation_euler

    # ---------------------------------------------------------- sampling
    @property
    def duration(self):
        ends = [k.end for k in (*self._vec.values(), *self._euler,
                                *self._delta_euler, self._quat,
                                self._axis_angle, *self._hide.values(),
                                *self._custom.values())]
        return max(ends, default=0.0)

    def _sample_vec(self, channel, t):
        seg = self._vec[channel].segment(t)
        if seg is None:
            return _REST[channel]
        (ta, va, _), (tb, vb, _), u = seg
        return tuple(a + (b - a) * u for a, b in zip(va, vb))

    def _sample_euler(self, tracks, t):
        out = []
        for track in tracks:
            seg = track.segment(t)
            if seg is None:
                out.append(0.0)
                continue
            (ta, va, _), (tb, vb, _), u = seg
            delta = (vb - va + 180.0) % 360.0 - 180.0   # shortest arc
            out.append(va + delta * u)
        return tuple(out)

    def _sample_quaternion(self, t):
        if self.rotation_mode == "quaternion":
            seg = self._quat.segment(t)
            if seg is None:
                return (1.0, 0.0, 0.0, 0.0)
            (_, qa, _), (_, qb, _), u = seg
            return quaternion_slerp(qa, qb, u)
        if self.rotation_mode == "axis_angle":
            seg = self._axis_angle.segment(t)
            if seg is None:
                return (1.0, 0.0, 0.0, 0.0)
            (_, (ax_a, ang_a), _), (_, (ax_b, ang_b), _), u = seg
            axis = tuple(a + (b - a) * u for a, b in zip(ax_a, ax_b))
            if math.sqrt(sum(c * c for c in axis)) < 1e-9:
                axis = ax_a
            delta = (ang_b - ang_a + 180.0) % 360.0 - 180.0
            return _axis_angle_to_quaternion(axis, ang_a + delta * u)
        return euler_to_quaternion(self._sample_euler(self._euler, t))

    def _sample_hide(self, channel, t):
        keys = self._hide[channel].keys
        value = False
        for time, hidden, _ in keys:      # stepped: hold until next key
            if time <= t:
                value = hidden
        return value

    def sample(self, time):
        """Composed transform at ``time`` seconds (delta applied)."""
        t = _finite(time, "time")
        loc, dloc = (self._sample_vec("location", t),
                     self._sample_vec("delta_location", t))
        scale, dscale = (self._sample_vec("scale", t),
                         self._sample_vec("delta_scale", t))
        quat = _quat_mul(
            euler_to_quaternion(self._sample_euler(self._delta_euler, t)),
            self._sample_quaternion(t))
        custom = {}
        for prop, track in self._custom.items():
            (_, va, _), (_, vb, _), u = track.segment(t)
            custom[prop] = va + (vb - va) * u
        return {
            "location": tuple(a + b for a, b in zip(loc, dloc)),
            "rotation_euler": quaternion_to_euler(quat),
            "rotation_quaternion": _qnorm(quat),
            "scale": tuple(a * b for a, b in zip(scale, dscale)),
            "hide_render": self._sample_hide("hide_render", t),
            "hide_viewport": self._sample_hide("hide_viewport", t),
            "custom": custom,
            "base": {"location": loc, "scale": scale,
                     "delta_location": dloc, "delta_scale": dscale},
        }

    def matrix_basis(self, time):
        """4x4 T*R*S (tuple of rows) of the composed transform."""
        s = self.sample(time)
        w, x, y, z = s["rotation_quaternion"]
        r = ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
              2 * (x * z + y * w)),
             (2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
              2 * (y * z - x * w)),
             (2 * (x * z - y * w), 2 * (y * z + x * w),
              1 - 2 * (x * x + y * y)))
        sc, loc = s["scale"], s["location"]
        return tuple(tuple(r[i][j] * sc[j] for j in range(3))
                     + (loc[i],) for i in range(3)) + ((0, 0, 0, 1),)

    def matrix_world(self, time, parent_matrix=None):
        """``parent_matrix @ matrix_basis`` (identity parent if None)."""
        basis = self.matrix_basis(time)
        if parent_matrix is None:
            return basis
        parent = tuple(tuple(_finite(c, "parent_matrix entry")
                             for c in row) for row in parent_matrix)
        if len(parent) != 4 or any(len(r) != 4 for r in parent):
            raise ValueError("parent_matrix must be 4x4")
        return _mat_mul(parent, basis)

    def apply(self, obj, time):
        """Write the sampled transform onto a duck-typed object."""
        s = self.sample(time)
        obj.location = s["location"]
        obj.rotation_euler = s["rotation_euler"]
        obj.rotation_quaternion = s["rotation_quaternion"]
        obj.scale = s["scale"]
        obj.hide_render = s["hide_render"]
        obj.hide_viewport = s["hide_viewport"]
        for prop, value in s["custom"].items():
            try:
                obj[prop] = value
            except TypeError:
                setattr(obj, prop, value)
        return obj

    def bake_to_frames(self, fps=24.0, start=0.0, end=None):
        fps = _finite(fps, "fps")
        if fps <= 0:
            raise ValueError("fps must be positive")
        start = _finite(start, "start")
        end = self.duration if end is None else _finite(end, "end")
        if end < start:
            raise ValueError("bake end must be >= start")
        count = int(math.floor((end - start) * fps + 1e-9))
        times = [start + i / fps for i in range(count + 1)]
        if times[-1] < end - 1e-9:
            times.append(end)
        return [(t, self.sample(t)) for t in times]

    # ------------------------------------------------------ serialization
    def to_dict(self):
        def dump(track):
            out = []
            for time, value, easing in track.keys:
                if not isinstance(easing, str):
                    raise ValueError("callable easing cannot serialize; "
                                     "use a named easing")
                out.append([time, value, easing])
            return out
        return {
            "name": self.name, "rotation_mode": self.rotation_mode,
            "vec": {k: dump(v) for k, v in self._vec.items()},
            "euler": [dump(t) for t in self._euler],
            "delta_euler": [dump(t) for t in self._delta_euler],
            "quaternion": dump(self._quat),
            "axis_angle": dump(self._axis_angle),
            "hide": {k: dump(v) for k, v in self._hide.items()},
            "custom": {k: dump(v) for k, v in self._custom.items()},
        }

    @classmethod
    def from_dict(cls, data):
        anim = cls(data["name"], data["rotation_mode"])

        def load(track, rows, conv=lambda v: v):
            for time, value, easing in rows:
                track.add(time, conv(value), easing)
        for channel, rows in data["vec"].items():
            load(anim._vec[channel], rows, lambda v: tuple(v))
        for track, rows in zip(anim._euler, data["euler"]):
            load(track, rows)
        for track, rows in zip(anim._delta_euler, data["delta_euler"]):
            load(track, rows)
        load(anim._quat, data["quaternion"], lambda v: tuple(v))
        load(anim._axis_angle, data["axis_angle"],
             lambda v: (tuple(v[0]), v[1]))
        for channel, rows in data["hide"].items():
            load(anim._hide[channel], rows, bool)
        for prop, rows in data["custom"].items():
            anim._custom[prop] = _Keyed()
            load(anim._custom[prop], rows)
        return anim


def describe() -> dict[str, Any]:
    return {"rotation_modes": list(ROTATION_MODES),
            "channels": ["location", "rotation", "scale",
                         "delta_location", "delta_rotation_euler",
                         "delta_scale", "hide_render", "hide_viewport",
                         "custom properties"],
            "matrix": "matrix_basis/matrix_world 4x4 T*R*S",
            "serialization": "to_dict/from_dict exact round-trip",
            "limits": "Euler XYZ only; no constraint-stack evaluation, "
                      "shape-key or material-node keying"}


def cheat_sheet() -> str:
    return ("anim = ObjectAnimation('Hero', rotation_mode='quaternion')\n"
            "anim.key_location(0, (0,0,0)).key_location(2, (4,0,1))\n"
            "anim.key_rotation_quaternion(2, (0.7071,0,0,0.7071))\n"
            "anim.key_delta_location(0, (0,0,0.5))  # composed on top\n"
            "anim.key_hide_render(1.0, True)        # stepped hold\n"
            "anim.key_custom('charge', 0, 0.0)\n"
            "anim.sample(1.0); anim.matrix_basis(1.0)\n"
            "anim.apply(obj, 1.0); anim.to_dict()   # exact round-trip")
