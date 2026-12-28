"""ashen_easy.constraints -- Blender-style object constraint stack.

Constraints act on the same plain state dict as
:mod:`ashen_easy.drivers` (``{name: {location, rotation(deg), scale,
props}}``, Z-up, metres).  A stack is evaluated top-to-bottom; each
constraint sees the result of the ones above it, blends by ``influence``
(0..1) and can be muted -- exactly Blender's stack semantics::

    from ashen_easy.constraints import ConstraintStack, CopyLocation, LimitLocation
    stack = ConstraintStack([
        CopyLocation("Hero", offset=(0, 0, 2)),          # hover above hero
        LimitLocation(z=(0.5, 3.0)),                     # never sink/fly off
    ])
    state = stack.evaluate(state, "Camera")              # input untouched

Types: CopyLocation / CopyRotation / CopyScale (per-axis, invert,
offset), LimitLocation / LimitRotation / LimitScale (per-axis min/max),
TrackTo (aim -Y? no: aim local +Y? see below), DampedTrack, ChildOf
(full parent transform with stored offset), Floor (stay above a target
plane), FollowPath (move along polyline points by ``offset`` 0..1 or a
driven prop), Transformation (map one channel range to another -- the
classic rig remap), Shrinkwrap-lite is intentionally absent (needs mesh
queries; use Floor).

TrackTo aims the object's local **+Y** axis at the target (Ashen is
Z-up, +Y north -- a character modelled facing +Y turns to face its
target) by setting rotation.z (yaw) and optionally rotation.x (pitch).
Camera look-at stays in animation.LookAtConstraint.
"""
from __future__ import annotations

import copy
import math

from .drivers import DriverError, _blank, _norm_state, get_channel, set_channel

__all__ = ["Constraint", "CopyLocation", "CopyRotation", "CopyScale",
           "CopyTransforms", "LimitLocation", "LimitRotation", "LimitScale",
           "LimitDistance", "TrackTo", "DampedTrack", "LockedTrack",
           "StretchTo", "ChildOf", "Floor", "FollowPath", "ClampTo",
           "MaintainVolume", "ActionConstraint", "Pivot", "Shrinkwrap",
           "ArmatureConstraint",
           "Transformation", "ConstraintStack", "constraint_from_dict",
           "cheat_sheet"]

_AXES = ("x", "y", "z")


def _vec3(v, what):
    v = tuple(float(x) for x in v)
    if len(v) != 3 or not all(math.isfinite(x) for x in v):
        raise DriverError(f"{what} must be 3 finite numbers, got {v!r}")
    return v


def _axes(axes):
    if axes is None:
        return (True, True, True)
    if isinstance(axes, str):
        axes = tuple(a in axes.lower() for a in _AXES)
    axes = tuple(bool(a) for a in axes)
    if len(axes) != 3:
        raise DriverError("axes must be like 'xz' or (True, False, True)")
    return axes


def _lerp_angle(a, b, t):
    if t >= 1.0:
        return float(b)  # exact goal; 180-degree edge otherwise lands a-180
    if t <= 0.0:
        return float(a)
    return a + ((b - a + 180.0) % 360.0 - 180.0) * t


class Constraint:
    """Base: name, influence, mute. Subclasses implement ``_goal`` returning
    a partial entry dict {channel: vec3} to blend toward."""
    type = "constraint"

    def __init__(self, name=None, influence=1.0, mute=False,
                 influence_curve=None):
        influence = float(influence)
        if not 0.0 <= influence <= 1.0:
            raise DriverError("influence must be in [0, 1]")
        self.name = name or self.type
        self.influence = influence
        self.mute = bool(mute)
        # FCurve / callable(frame)->0..1 / number: animated influence
        self.influence_curve = influence_curve

    def effective_influence(self, frame=0.0):
        curve = self.influence_curve
        if curve is None:
            return self.influence
        value = curve.evaluate(frame) if hasattr(curve, "evaluate") else \
            float(curve(frame)) if callable(curve) else float(curve)
        return self.influence * min(max(value, 0.0), 1.0)

    def _goal(self, state, owner, frame, fps):  # pragma: no cover
        raise NotImplementedError

    def apply(self, state, owner, frame=0.0, fps=24.0):
        influence = self.effective_influence(frame)
        if self.mute or influence == 0.0:
            return state
        if owner not in state:
            raise DriverError(f"constraint {self.name!r}: no object {owner!r}")
        goal = self._goal(state, owner, frame, fps)
        entry = state[owner]
        for channel, target in goal.items():
            cur = entry[channel]
            if channel == "rotation":
                entry[channel] = tuple(
                    _lerp_angle(cur[i], target[i], influence)
                    for i in range(3))
            else:
                entry[channel] = tuple(
                    cur[i] + (target[i] - cur[i]) * influence
                    for i in range(3))
        return state

    def validate(self, state=None, owner=None):
        """Validation errors for this constraint (empty list = valid).

        Checks influence/name, self-reference and (when ``state`` given)
        that named targets exist, plus finite numeric params.  Never
        raises for a bad constraint -- it reports, so a whole stack can
        be checked in one pass (Blender-style constraint validation)."""
        errors = []
        if not isinstance(self.name, str) or not self.name:
            errors.append("constraint name must be a non-empty string")
        if not math.isfinite(self.influence) or \
                not 0.0 <= self.influence <= 1.0:
            errors.append(f"influence {self.influence!r} not in [0, 1]")
        target = getattr(self, "target", None)
        if isinstance(target, str):
            if not target:
                errors.append("target must be a non-empty object name")
            if owner is not None and target == owner:
                errors.append(f"target {target!r} is the owner itself")
            if state is not None and target not in state:
                errors.append(f"target {target!r} not in state")
        for name, _w in getattr(self, "targets", ()):
            if state is not None and name not in state:
                errors.append(f"target {name!r} not in state")
            if owner is not None and name == owner:
                errors.append(f"target {name!r} is the owner itself")
        for key, value in self._params().items():
            flat = value if isinstance(value, (list, tuple)) else [value]
            for item in flat:
                if isinstance(item, (list, tuple)):
                    flat2 = item
                else:
                    flat2 = [item]
                for v in flat2:
                    if isinstance(v, float) and not math.isfinite(v):
                        errors.append(f"{key} has non-finite value {v!r}")
        for i, lim in enumerate(getattr(self, "limits", ())):
            if lim and lim[0] is not None and lim[1] is not None \
                    and lim[0] > lim[1]:
                errors.append(f"limit {_AXES[i]}: min {lim[0]} > max {lim[1]}")
        if getattr(self, "duration", None) is not None and \
                float(self.duration) <= 0:
            errors.append("duration must be positive")
        if owner is not None and state is not None and owner not in state:
            errors.append(f"owner {owner!r} not in state")
        return errors

    def _params(self):
        return {}

    def to_dict(self):
        d = {"type": self.type, "name": self.name,
             "influence": self.influence, "mute": self.mute,
             **self._params()}
        if self.influence_curve is not None and \
                hasattr(self.influence_curve, "to_dict"):
            d["influence_curve"] = self.influence_curve.to_dict()
        return d

    def __repr__(self):
        return f"{type(self).__name__}({self.name!r}, influence={self.influence})"


class _Copy(Constraint):
    channel = "location"

    def __init__(self, target, axes=None, offset=(0, 0, 0), invert=False,
                 **kw):
        super().__init__(**kw)
        if not isinstance(target, str) or not target:
            raise DriverError("target must be an object name")
        self.target, self.axes = target, _axes(axes)
        self.offset = _vec3(offset, "offset")
        self.invert = bool(invert)

    def _goal(self, state, owner, frame, fps):
        if self.target not in state:
            raise DriverError(f"{self.name}: target {self.target!r} not in state")
        src, cur = state[self.target][self.channel], state[owner][self.channel]
        sign = -1.0 if self.invert else 1.0
        base = 0.0 if self.channel != "scale" else 1.0
        return {self.channel: tuple(
            (sign * src[i] + self.offset[i] if self.channel != "scale"
             else src[i] * (self.offset[i] if self.offset[i] else 1.0))
            if self.axes[i] else cur[i] for i in range(3))}

    def maintain_offset(self, state, owner):
        """Capture the current owner-target delta as ``offset`` so
        applying this constraint does not move the owner (Blender
        'maintain offset').  Returns the captured offset."""
        if self.target not in state:
            raise DriverError(f"{self.name}: target {self.target!r} not in state")
        if owner not in state:
            raise DriverError(f"{self.name}: no object {owner!r}")
        src = state[self.target][self.channel]
        cur = state[owner][self.channel]
        sign = -1.0 if self.invert else 1.0
        offset = list(self.offset)
        for i in range(3):
            if not self.axes[i]:
                continue
            if self.channel == "scale":
                if src[i] == 0:
                    raise DriverError(
                        f"{self.name}: cannot maintain offset, target "
                        f"scale {_AXES[i]} is 0")
                offset[i] = cur[i] / src[i]
            else:
                offset[i] = cur[i] - sign * src[i]
        self.offset = _vec3(offset, "offset")
        return self.offset

    capture_offset = maintain_offset

    def _params(self):
        return {"target": self.target, "axes": list(self.axes),
                "offset": list(self.offset), "invert": self.invert}


class CopyLocation(_Copy):
    type, channel = "copy_location", "location"


class CopyRotation(_Copy):
    type, channel = "copy_rotation", "rotation"


class CopyScale(_Copy):
    type, channel = "copy_scale", "scale"


class _Limit(Constraint):
    channel = "location"

    def __init__(self, x=None, y=None, z=None, **kw):
        super().__init__(**kw)
        self.limits = []
        for axis, lim in zip(_AXES, (x, y, z)):
            if lim is None:
                self.limits.append(None)
                continue
            lo, hi = lim
            lo = None if lo is None else float(lo)
            hi = None if hi is None else float(hi)
            if lo is not None and hi is not None and lo > hi:
                raise DriverError(f"limit {axis}: min {lo} > max {hi}")
            self.limits.append((lo, hi))

    def _goal(self, state, owner, frame, fps):
        cur = state[owner][self.channel]
        out = []
        for i, lim in enumerate(self.limits):
            v = cur[i]
            if lim:
                if lim[0] is not None:
                    v = max(v, lim[0])
                if lim[1] is not None:
                    v = min(v, lim[1])
            out.append(v)
        return {self.channel: tuple(out)}

    def _params(self):
        return {a: (list(l) if l else None)
                for a, l in zip(_AXES, self.limits)}


class LimitLocation(_Limit):
    type, channel = "limit_location", "location"


class LimitRotation(_Limit):
    type, channel = "limit_rotation", "rotation"


class LimitScale(_Limit):
    type, channel = "limit_scale", "scale"


class TrackTo(Constraint):
    """Yaw (+ optional pitch) so local +Y faces ``target`` (object name or
    (x,y,z) point). ``up`` is world Z; pitch uses rotation.x."""
    type = "track_to"

    def __init__(self, target, pitch=True, offset=(0, 0, 0), **kw):
        super().__init__(**kw)
        self.target, self.pitch = target, bool(pitch)
        self.offset = _vec3(offset, "offset")

    def _point(self, state):
        if isinstance(self.target, str):
            if self.target not in state:
                raise DriverError(f"{self.name}: target {self.target!r} missing")
            p = state[self.target]["location"]
        else:
            p = _vec3(self.target, "target")
        return tuple(p[i] + self.offset[i] for i in range(3))

    def _goal(self, state, owner, frame, fps):
        eye = state[owner]["location"]
        p = self._point(state)
        dx, dy, dz = (p[i] - eye[i] for i in range(3))
        if abs(dx) < 1e-12 and abs(dy) < 1e-12 and abs(dz) < 1e-12:
            raise DriverError(f"{self.name}: target coincides with {owner!r}")
        yaw = math.degrees(math.atan2(dx, dy))       # +Y forward, Z-up
        cur = state[owner]["rotation"]
        pitch = math.degrees(math.atan2(dz, math.hypot(dx, dy))) \
            if self.pitch else cur[0]
        return {"rotation": (pitch, cur[1], yaw)}

    def _params(self):
        return {"target": self.target if isinstance(self.target, str)
                else list(self.target), "pitch": self.pitch,
                "offset": list(self.offset)}


class DampedTrack(TrackTo):
    """TrackTo that turns at most ``max_degrees_per_second`` toward the
    target each evaluation (needs the previous rotation in state and a
    frame step: pass fps; step = 1/fps)."""
    type = "damped_track"

    def __init__(self, target, max_degrees_per_second=90.0, **kw):
        super().__init__(target, **kw)
        if float(max_degrees_per_second) <= 0:
            raise DriverError("max_degrees_per_second must be positive")
        self.max_dps = float(max_degrees_per_second)

    def _goal(self, state, owner, frame, fps):
        goal = super()._goal(state, owner, frame, fps)["rotation"]
        cur = state[owner]["rotation"]
        step = self.max_dps / float(fps) if fps else self.max_dps
        out = []
        for i in range(3):
            delta = (goal[i] - cur[i] + 180.0) % 360.0 - 180.0
            out.append(cur[i] + max(-step, min(step, delta)))
        return {"rotation": tuple(out)}

    def _params(self):
        return {**super()._params(),
                "max_degrees_per_second": self.max_dps}


def _rot_zxy(rotation):
    """Rotation matrix rows for Rz@Ry@Rx (scene_graph convention)."""
    rx, ry, rz = (math.radians(a) for a in rotation)
    cx, sx, cy, sy, cz, sz = (math.cos(rx), math.sin(rx), math.cos(ry),
                              math.sin(ry), math.cos(rz), math.sin(rz))
    return ((cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
            (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
            (-sy, cy * sx, cy * cx))


class ChildOf(Constraint):
    """Parent transform: owner location = parent location + parent
    rotation applied to ``offset``; owner rotation = parent + own offset
    rotation (Euler-add approximation, exact for single-axis parents --
    documented, not hidden)."""
    type = "child_of"

    def __init__(self, target, offset=(0, 0, 0), rotation_offset=(0, 0, 0),
                 **kw):
        super().__init__(**kw)
        if not isinstance(target, str) or not target:
            raise DriverError("ChildOf target must be an object name")
        self.target = target
        self.offset = _vec3(offset, "offset")
        self.rotation_offset = _vec3(rotation_offset, "rotation_offset")

    def _goal(self, state, owner, frame, fps):
        if self.target not in state:
            raise DriverError(f"{self.name}: target {self.target!r} missing")
        parent = state[self.target]
        m = _rot_zxy(parent["rotation"])
        rotated = tuple(sum(m[r][c] * self.offset[c] for c in range(3))
                        for r in range(3))
        loc = tuple(parent["location"][i] + rotated[i] for i in range(3))
        rot = tuple(parent["rotation"][i] + self.rotation_offset[i]
                    for i in range(3))
        return {"location": loc, "rotation": rot}

    def _capture(self, state, owner, target):
        """Offset/rotation_offset making the goal equal owner's current
        world transform under parent ``target``."""
        parent = state[target]
        m = _rot_zxy(parent["rotation"])
        delta = tuple(state[owner]["location"][i] - parent["location"][i]
                      for i in range(3))
        # offset = R^T @ delta (inverse rotation of the parent)
        offset = tuple(sum(m[c][r] * delta[c] for c in range(3))
                       for r in range(3))
        rot_off = tuple(state[owner]["rotation"][i]
                        - parent["rotation"][i] for i in range(3))
        return _vec3(offset, "offset"), _vec3(rot_off, "rotation_offset")

    def set_inverse(self, state, owner):
        """Maintain offset: capture offset from the current parent so
        applying the constraint does not move the owner."""
        if self.target not in state or owner not in state:
            raise DriverError(f"{self.name}: target/owner not in state")
        self.offset, self.rotation_offset = self._capture(
            state, owner, self.target)
        return self.offset

    def switch_parent(self, state, owner, new_target,
                      keep_transform=True, frame=0.0, fps=24.0):
        """Switch parent to ``new_target`` (Blender Child-Of parent
        switch).  With ``keep_transform`` the owner's current evaluated
        world transform is preserved exactly (new offset captured);
        without it the stored offset is kept and the owner jumps to the
        new parent.  Returns a report dict; state itself is untouched."""
        if not isinstance(new_target, str) or not new_target:
            raise DriverError("new_target must be an object name")
        if new_target == owner:
            raise DriverError("cannot parent an object to itself")
        if new_target not in state:
            raise DriverError(f"{self.name}: target {new_target!r} missing")
        if owner not in state:
            raise DriverError(f"{self.name}: no object {owner!r}")
        world = _norm_state(copy.deepcopy(state))
        if self.target in world and not self.mute:
            self.apply(world, owner, frame, fps)
        before = {"location": world[owner]["location"],
                  "rotation": world[owner]["rotation"]}
        old_target = self.target
        if keep_transform:
            self.offset, self.rotation_offset = self._capture(
                world, owner, new_target)
        self.target = new_target
        after_state = _norm_state(copy.deepcopy(state))
        self.apply(after_state, owner, frame, fps)
        after = {"location": after_state[owner]["location"],
                 "rotation": after_state[owner]["rotation"]}
        return {"from": old_target, "to": new_target,
                "keep_transform": bool(keep_transform),
                "offset": self.offset,
                "rotation_offset": self.rotation_offset,
                "world_before": before, "world_after": after}

    def _params(self):
        return {"target": self.target, "offset": list(self.offset),
                "rotation_offset": list(self.rotation_offset)}


class Floor(Constraint):
    """Keep owner at/above ``target`` height + ``offset`` (target: object
    name, number, or None = world z=0). Only raises, never lowers."""
    type = "floor"

    def __init__(self, target=None, offset=0.0, **kw):
        super().__init__(**kw)
        self.target, self.offset = target, float(offset)

    def _goal(self, state, owner, frame, fps):
        if self.target is None:
            base = 0.0
        elif isinstance(self.target, str):
            if self.target not in state:
                raise DriverError(f"{self.name}: target {self.target!r} missing")
            base = state[self.target]["location"][2]
        else:
            base = float(self.target)
        cur = state[owner]["location"]
        return {"location": (cur[0], cur[1], max(cur[2], base + self.offset))}

    def _params(self):
        return {"target": self.target, "offset": self.offset}


class FollowPath(Constraint):
    """Move along polyline ``points``; position parameter from ``offset``
    (0..1), a channel path ``offset_channel`` (e.g. driven prop), or
    frame/duration when ``duration`` is set. ``loop`` wraps, else clamps.
    Optionally yaw to face travel direction (``face=True``)."""
    type = "follow_path"

    def __init__(self, points, offset=0.0, offset_channel=None,
                 duration=None, loop=False, face=False, **kw):
        super().__init__(**kw)
        pts = [_vec3(p, "point") for p in points]
        if len(pts) < 2:
            raise DriverError("FollowPath needs at least 2 points")
        if duration is not None and float(duration) <= 0:
            raise DriverError("FollowPath duration must be positive")
        if not math.isfinite(float(offset)):
            raise DriverError("FollowPath offset must be finite")
        self.points, self.offset = pts, float(offset)
        self.offset_channel, self.duration = offset_channel, duration
        self.loop, self.face = bool(loop), bool(face)
        self._seg = [math.dist(pts[i], pts[i + 1])
                     for i in range(len(pts) - 1)]
        self.length = sum(self._seg)
        if self.length <= 0:
            raise DriverError("FollowPath points are all identical")

    def point_at(self, u):
        u = u % 1.0 if self.loop else min(max(u, 0.0), 1.0)
        dist = u * self.length
        for i, seg in enumerate(self._seg):
            if dist <= seg or i == len(self._seg) - 1:
                t = 0.0 if seg == 0 else min(dist / seg, 1.0)
                a, b = self.points[i], self.points[i + 1]
                pos = tuple(a[k] + (b[k] - a[k]) * t for k in range(3))
                direction = tuple(b[k] - a[k] for k in range(3))
                return pos, direction
            dist -= seg
        return self.points[-1], (0.0, 1.0, 0.0)  # pragma: no cover

    def _goal(self, state, owner, frame, fps):
        if self.offset_channel:
            u = get_channel(state, self.offset_channel)
        elif self.duration:
            u = (frame / float(fps) if fps else frame) / float(self.duration)
        else:
            u = self.offset
        pos, direction = self.point_at(u)
        goal = {"location": pos}
        if self.face and (direction[0] or direction[1]):
            cur = state[owner]["rotation"]
            yaw = math.degrees(math.atan2(direction[0], direction[1]))
            goal["rotation"] = (cur[0], cur[1], yaw)
        return goal

    def _params(self):
        return {"points": [list(p) for p in self.points],
                "offset": self.offset, "offset_channel": self.offset_channel,
                "duration": self.duration, "loop": self.loop,
                "face": self.face}


class Transformation(Constraint):
    """Remap a source channel range onto a destination channel range
    (Blender Transformation constraint, single-channel form):
    dst = dst_min + clamp((src-src_min)/(src_max-src_min)) * (dst_max-dst_min).
    Applied via set_channel after blending, so influence lerps the value."""
    type = "transformation"

    def __init__(self, source, destination, src_range=(0.0, 1.0),
                 dst_range=(0.0, 90.0), clamp=True, **kw):
        super().__init__(**kw)
        from .drivers import parse_path
        parse_path(source); parse_path(destination)
        if src_range[0] == src_range[1]:
            raise DriverError("src_range must span a non-zero range")
        self.source, self.destination = source, destination
        self.src_range = tuple(float(v) for v in src_range)
        self.dst_range = tuple(float(v) for v in dst_range)
        self.clamp = bool(clamp)

    def apply(self, state, owner, frame=0.0, fps=24.0):
        influence = self.effective_influence(frame)
        if self.mute or influence == 0.0:
            return state
        src = get_channel(state, self.source)
        t = (src - self.src_range[0]) / (self.src_range[1] - self.src_range[0])
        if self.clamp:
            t = min(max(t, 0.0), 1.0)
        goal = self.dst_range[0] + t * (self.dst_range[1] - self.dst_range[0])
        cur = get_channel(state, self.destination)
        set_channel(state, self.destination,
                    cur + (goal - cur) * influence)
        return state

    def _params(self):
        return {"source": self.source, "destination": self.destination,
                "src_range": list(self.src_range),
                "dst_range": list(self.dst_range), "clamp": self.clamp}



class CopyTransforms(Constraint):
    """Copy location+rotation+scale from target (per-channel toggles)."""
    type = "copy_transforms"

    def __init__(self, target, location=True, rotation=True, scale=True,
                 **kw):
        super().__init__(**kw)
        self.target = target
        self.channels = tuple(c for c, on in
                              (("location", location), ("rotation", rotation),
                               ("scale", scale)) if on)

    def _goal(self, state, owner, frame, fps):
        if self.target not in state:
            raise DriverError(f"{self.name}: target {self.target!r} missing")
        return {c: state[self.target][c] for c in self.channels}

    def _params(self):
        return {"target": self.target,
                "location": "location" in self.channels,
                "rotation": "rotation" in self.channels,
                "scale": "scale" in self.channels}


class LimitDistance(Constraint):
    """Keep owner within/at/beyond ``distance`` of target.
    ``mode``: 'inside' (clamp max), 'outside' (clamp min), 'on_surface'
    (exactly). Movement is along the owner-target line."""
    type = "limit_distance"

    def __init__(self, target, distance=1.0, mode="inside", **kw):
        super().__init__(**kw)
        if mode not in ("inside", "outside", "on_surface"):
            raise DriverError("mode must be inside/outside/on_surface")
        if float(distance) < 0:
            raise DriverError("distance must be nonnegative")
        self.target, self.distance, self.mode = target, float(distance), mode

    def _goal(self, state, owner, frame, fps):
        centre = state[self.target]["location"] \
            if isinstance(self.target, str) else _vec3(self.target, "target")
        cur = state[owner]["location"]
        delta = tuple(cur[i] - centre[i] for i in range(3))
        dist = math.sqrt(sum(d * d for d in delta))
        if dist < 1e-12:
            if self.mode == "inside":
                return {"location": cur}
            delta, dist = (0.0, 1.0, 0.0), 1.0
        goal_dist = {"inside": min(dist, self.distance),
                     "outside": max(dist, self.distance),
                     "on_surface": self.distance}[self.mode]
        return {"location": tuple(centre[i] + delta[i] / dist * goal_dist
                                  for i in range(3))}

    def _params(self):
        return {"target": self.target if isinstance(self.target, str)
                else list(self.target), "distance": self.distance,
                "mode": self.mode}


class StretchTo(Constraint):
    """Aim +Y at target and stretch scale.y by distance/rest_length
    (Blender Stretch To). ``volume`` 0..1: bulge scale.x/z by
    1/sqrt(stretch) blended by volume (cartoon squash & stretch)."""
    type = "stretch_to"

    def __init__(self, target, rest_length=1.0, volume=0.0, **kw):
        super().__init__(**kw)
        if float(rest_length) <= 0:
            raise DriverError("rest_length must be positive")
        if not 0 <= float(volume) <= 1:
            raise DriverError("volume must be in [0, 1]")
        self.target = target
        self.rest_length, self.volume = float(rest_length), float(volume)

    def _goal(self, state, owner, frame, fps):
        p = state[self.target]["location"] \
            if isinstance(self.target, str) else _vec3(self.target, "target")
        eye = state[owner]["location"]
        dx, dy, dz = (p[i] - eye[i] for i in range(3))
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist < 1e-12:
            raise DriverError(f"{self.name}: target coincides with {owner!r}")
        cur_rot, cur_scale = state[owner]["rotation"], state[owner]["scale"]
        yaw = math.degrees(math.atan2(dx, dy))
        pitch = math.degrees(math.atan2(dz, math.hypot(dx, dy)))
        stretch = dist / self.rest_length
        bulge = 1.0 + (1.0 / math.sqrt(max(stretch, 1e-9)) - 1.0) * self.volume
        return {"rotation": (pitch, cur_rot[1], yaw),
                "scale": (cur_scale[0] * bulge, stretch,
                          cur_scale[2] * bulge)}

    def _params(self):
        return {"target": self.target if isinstance(self.target, str)
                else list(self.target), "rest_length": self.rest_length,
                "volume": self.volume}


class LockedTrack(Constraint):
    """Track target with ``track_axis`` while ``lock_axis`` stays fixed
    (Blender Locked Track -- e.g. a turret: track +Y, lock Z up, yaw
    only). Implemented for lock_axis='z' (yaw) and 'y'/'x' pitch/roll
    single-axis forms."""
    type = "locked_track"

    def __init__(self, target, track_axis="y", lock_axis="z", **kw):
        super().__init__(**kw)
        if track_axis not in _AXES or lock_axis not in _AXES \
                or track_axis == lock_axis:
            raise DriverError("track_axis/lock_axis must differ, in xyz")
        self.target, self.track_axis, self.lock_axis = \
            target, track_axis, lock_axis

    def _goal(self, state, owner, frame, fps):
        p = state[self.target]["location"] \
            if isinstance(self.target, str) else _vec3(self.target, "target")
        eye = state[owner]["location"]
        dx, dy, dz = (p[i] - eye[i] for i in range(3))
        cur = list(state[owner]["rotation"])
        if self.lock_axis == "z":       # yaw about Z, keep pitch/roll
            cur[2] = math.degrees(math.atan2(dx, dy)) \
                if self.track_axis == "y" else \
                math.degrees(math.atan2(dy, dx))
        elif self.lock_axis == "y":     # pitch about X
            cur[0] = math.degrees(math.atan2(dz, math.hypot(dx, dy)))
        else:                           # lock x: roll about Y
            cur[1] = math.degrees(math.atan2(dx, math.hypot(dy, dz)))
        return {"rotation": tuple(cur)}

    def _params(self):
        return {"target": self.target if isinstance(self.target, str)
                else list(self.target), "track_axis": self.track_axis,
                "lock_axis": self.lock_axis}


class ClampTo(Constraint):
    """Clamp owner position to the nearest point on a polyline curve
    (Blender Clamp To, curve as points; ``cyclic`` closes the loop)."""
    type = "clamp_to"

    def __init__(self, points, cyclic=False, **kw):
        super().__init__(**kw)
        pts = [_vec3(p, "point") for p in points]
        if len(pts) < 2:
            raise DriverError("ClampTo needs at least 2 points")
        self.points, self.cyclic = pts, bool(cyclic)

    def nearest(self, pos):
        pts = self.points + ([self.points[0]] if self.cyclic else [])
        best, best_d = None, None
        for a, b in zip(pts, pts[1:]):
            ab = tuple(b[i] - a[i] for i in range(3))
            denom = sum(v * v for v in ab)
            t = 0.0 if denom == 0 else min(max(
                sum((pos[i] - a[i]) * ab[i] for i in range(3)) / denom,
                0.0), 1.0)
            cand = tuple(a[i] + ab[i] * t for i in range(3))
            d = math.dist(pos, cand)
            if best_d is None or d < best_d:
                best, best_d = cand, d
        return best

    def _goal(self, state, owner, frame, fps):
        return {"location": self.nearest(state[owner]["location"])}

    def _params(self):
        return {"points": [list(p) for p in self.points],
                "cyclic": self.cyclic}


class MaintainVolume(Constraint):
    """Keep scale product constant: after another constraint scales
    ``free_axis``... actually compensates the *other* axes when the
    owner scale deviates from ``base_scale`` product (Blender Maintain
    Volume, single-axis free form): free axis kept, other two scaled by
    sqrt(base_product / current_product_without_free)... see goal."""
    type = "maintain_volume"

    def __init__(self, free_axis="y", base_scale=(1.0, 1.0, 1.0), **kw):
        super().__init__(**kw)
        if free_axis not in _AXES:
            raise DriverError("free_axis must be x, y or z")
        self.free_axis = free_axis
        self.base_scale = _vec3(base_scale, "base_scale")

    def _goal(self, state, owner, frame, fps):
        cur = state[owner]["scale"]
        free = _AXES.index(self.free_axis)
        base_product = self.base_scale[0] * self.base_scale[1] \
            * self.base_scale[2]
        if cur[free] == 0:
            raise DriverError("maintain_volume: free-axis scale is 0")
        others = [i for i in range(3) if i != free]
        # Each other axis: base * sqrt(base_product / (free*base_others))
        ratio = math.sqrt(abs(base_product /
                              (cur[free] * self.base_scale[others[0]]
                               * self.base_scale[others[1]])))
        out = list(cur)
        for i in others:
            out[i] = self.base_scale[i] * ratio
        return {"scale": tuple(out)}

    def _params(self):
        return {"free_axis": self.free_axis,
                "base_scale": list(self.base_scale)}


class ActionConstraint(Constraint):
    """Drive an Action's channels from a source channel range (Blender
    Action constraint): source value in ``src_range`` maps to action
    frame in ``frame_range``; each F-curve value is written to
    ``<owner>.<data_path>.<axis>`` (data_path like 'location'/'props.x'
    is not supported -- use location/rotation/scale + array_index, or
    props with array_index naming via data_path='props.<key>')."""
    type = "action"

    def __init__(self, action, source, src_range=(0.0, 1.0),
                 frame_range=None, **kw):
        super().__init__(**kw)
        from .drivers import parse_path
        parse_path(source)
        if src_range[0] == src_range[1]:
            raise DriverError("src_range must span a non-zero range")
        if isinstance(action, dict):
            from .animation import Action
            action = Action.from_dict(action)
        if not hasattr(action, "evaluate"):
            raise DriverError("action must be an animation.Action or dict")
        self.action, self.source = action, source
        self.src_range = tuple(float(v) for v in src_range)
        self.frame_range = tuple(frame_range) if frame_range is not None \
            else tuple(action.frame_range)

    def apply(self, state, owner, frame=0.0, fps=24.0):
        influence = self.effective_influence(frame)
        if self.mute or influence == 0.0:
            return state
        src = get_channel(state, self.source)
        u = min(max((src - self.src_range[0])
                    / (self.src_range[1] - self.src_range[0]), 0.0), 1.0)
        action_frame = self.frame_range[0] + u * \
            (self.frame_range[1] - self.frame_range[0])
        for (data_path, index), value in \
                self.action.evaluate(action_frame).items():
            if data_path.startswith("props."):
                path = f"{owner}.props.{data_path[6:]}"
            elif data_path in ("location", "rotation", "scale"):
                path = f"{owner}.{data_path}.{'xyz'[index]}"
            else:
                continue
            cur = get_channel(state, path) \
                if not data_path.startswith("props.") or \
                data_path[6:] in state.get(owner, {}).get("props", {}) \
                else value
            set_channel(state, path, cur + (value - cur) * influence)
        return state

    def _params(self):
        return {"action": self.action.to_dict(), "source": self.source,
                "src_range": list(self.src_range),
                "frame_range": list(self.frame_range)}



def _sub3(a, b): return tuple(a[i] - b[i] for i in range(3))
def _add3(a, b): return tuple(a[i] + b[i] for i in range(3))
def _dot3(a, b): return sum(a[i] * b[i] for i in range(3))
def _closest_on_triangle(p, a, b, c):
    """Closest point on triangle abc to p (Ericson, RTCD 5.1.5)."""
    ab, ac, ap = _sub3(b, a), _sub3(c, a), _sub3(p, a)
    d1, d2 = _dot3(ab, ap), _dot3(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return a
    bp = _sub3(p, b)
    d3, d4 = _dot3(ab, bp), _dot3(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return _add3(a, tuple(v * x for x in ab))
    cp = _sub3(p, c)
    d5, d6 = _dot3(ab, cp), _dot3(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return _add3(a, tuple(w * x for x in ac))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return _add3(b, tuple(w * x for x in _sub3(c, b)))
    denom = 1.0 / (va + vb + vc)
    v, w = vb * denom, vc * denom
    return _add3(a, tuple(ab[i] * v + ac[i] * w for i in range(3)))


class Pivot(Constraint):
    """Blender Pivot constraint: owner rotates about the target's
    location.  ``offset`` is the owner's rest offset from the pivot;
    the goal location is pivot + R(owner rotation) @ offset, so keying
    the owner's rotation orbits it around the pivot (door hinge, crane
    slew).  ``rotation_range`` optionally clamps owner z-rotation."""
    type = "pivot"

    def __init__(self, target, offset=(1.0, 0.0, 0.0), **kw):
        super().__init__(**kw)
        self.target = target
        self.offset = _vec3(offset, "offset")

    def _goal(self, state, owner, frame, fps):
        if self.target not in state:
            raise DriverError(f"{self.name}: target {self.target!r} missing")
        pivot = state[self.target]["location"]
        m = _rot_zxy(state[owner]["rotation"])
        rotated = tuple(sum(m[r][c] * self.offset[c] for c in range(3))
                        for r in range(3))
        return {"location": _add3(pivot, rotated)}

    def _params(self):
        return {"target": self.target, "offset": list(self.offset)}


class Shrinkwrap(Constraint):
    """Blender Shrinkwrap constraint (nearest surface point): owner
    location snaps to the closest point on a triangle mesh
    (``vertices`` + ``faces``) or point cloud (``points``), lifted by
    ``offset`` along world +Z (or the surface normal when
    ``along_normal=True`` and faces are given)."""
    type = "shrinkwrap"

    def __init__(self, points=None, vertices=None, faces=None,
                 offset=0.0, along_normal=False, **kw):
        super().__init__(**kw)
        if points is None and (vertices is None or faces is None):
            raise DriverError("Shrinkwrap needs points= or "
                              "vertices=+faces=")
        self.points = [_vec3(p, "point") for p in points] if points else None
        self.vertices = [_vec3(v, "vertex") for v in vertices] \
            if vertices else None
        self.faces = [tuple(int(i) for i in f) for f in faces] \
            if faces else None
        if self.faces and any(len(f) != 3 for f in self.faces):
            raise DriverError("Shrinkwrap faces must be triangles")
        self.offset = float(offset)
        self.along_normal = bool(along_normal)

    def nearest(self, pos):
        """(closest_point, normal_or_None) on the target surface."""
        pos = _vec3(pos, "pos")
        if self.points:
            return min(self.points, key=lambda p: math.dist(p, pos)), None
        best, best_normal, best_dist = None, None, None
        for face in self.faces:
            a, b, c = (self.vertices[i] for i in face)
            point = _closest_on_triangle(pos, a, b, c)
            dist = math.dist(point, pos)
            if best_dist is None or dist < best_dist:
                u, v = _sub3(b, a), _sub3(c, a)
                normal = (u[1] * v[2] - u[2] * v[1],
                          u[2] * v[0] - u[0] * v[2],
                          u[0] * v[1] - u[1] * v[0])
                length = math.sqrt(_dot3(normal, normal)) or 1.0
                best, best_dist = point, dist
                best_normal = tuple(x / length for x in normal)
        return best, best_normal

    def _goal(self, state, owner, frame, fps):
        point, normal = self.nearest(state[owner]["location"])
        lift = normal if (self.along_normal and normal) else (0.0, 0.0, 1.0)
        return {"location": _add3(point, tuple(self.offset * x
                                               for x in lift))}

    def _params(self):
        return {"points": [list(p) for p in self.points]
                if self.points else None,
                "vertices": [list(v) for v in self.vertices]
                if self.vertices else None,
                "faces": [list(f) for f in self.faces] if self.faces else None,
                "offset": self.offset, "along_normal": self.along_normal}


class ArmatureConstraint(Constraint):
    """Blender Armature constraint: owner transform is the weighted
    average of several targets' transforms (multi-bone deform
    blending).  ``targets``: [(name, weight), ...]; rotation blends by
    shortest-arc angle lerp per axis."""
    type = "armature"

    def __init__(self, targets, **kw):
        super().__init__(**kw)
        self.targets = [(str(name), float(w)) for name, w in targets]
        if not self.targets or sum(w for _, w in self.targets) <= 0:
            raise DriverError("ArmatureConstraint needs targets with "
                              "positive total weight")

    def _goal(self, state, owner, frame, fps):
        missing = [n for n, _ in self.targets if n not in state]
        if missing:
            raise DriverError(f"{self.name}: targets missing {missing}")
        total = sum(w for _, w in self.targets)
        goal = {}
        for channel in ("location", "scale"):
            goal[channel] = tuple(
                sum(state[name][channel][i] * w
                    for name, w in self.targets) / total
                for i in range(3))
        # rotation: weighted shortest-arc from the first target
        base = state[self.targets[0][0]]["rotation"]
        goal["rotation"] = tuple(
            base[i] + sum(w * ((state[name]["rotation"][i] - base[i]
                                + 180.0) % 360.0 - 180.0)
                          for name, w in self.targets) / total
            for i in range(3))
        return goal

    def _params(self):
        return {"targets": [[n, w] for n, w in self.targets]}


_TYPES = {c.type: c for c in (CopyLocation, CopyRotation, CopyScale,
                              CopyTransforms, LimitLocation, LimitRotation,
                              LimitScale, LimitDistance, TrackTo,
                              DampedTrack, LockedTrack, StretchTo, ChildOf,
                              Floor, FollowPath, ClampTo, MaintainVolume,
                              ActionConstraint, Transformation, Pivot, Shrinkwrap,
                              ArmatureConstraint)}


def constraint_from_dict(d):
    cls = _TYPES.get(d.get("type"))
    if cls is None:
        raise DriverError(f"unknown constraint type {d.get('type')!r}; "
                          f"have {', '.join(sorted(_TYPES))}")
    kw = {k: v for k, v in d.items() if k != "type"}
    if isinstance(kw.get("influence_curve"), dict):
        from .animation import FCurve
        kw["influence_curve"] = FCurve.from_dict(kw["influence_curve"])
    return cls(**kw)


class ConstraintStack:
    """Ordered constraints for one object; evaluate top-to-bottom."""

    def __init__(self, constraints=()):
        self.constraints = list(constraints)
        for c in self.constraints:
            if not isinstance(c, Constraint):
                raise DriverError(f"not a constraint: {c!r}")

    def add(self, constraint):
        if not isinstance(constraint, Constraint):
            raise DriverError(f"not a constraint: {constraint!r}")
        self.constraints.append(constraint)
        return constraint

    def validate(self, state=None, owner=None):
        """Whole-stack validation report: {ok, checked, errors:[...]}.
        Duplicate constraint names and per-constraint errors (missing /
        self targets, bad influence, inverted limits, ...) are all
        collected in one pass instead of raising on the first."""
        errors = []
        seen = set()
        for c in self.constraints:
            if c.name in seen:
                errors.append({"constraint": c.name, "type": c.type,
                               "error": f"duplicate constraint name {c.name!r}"})
            seen.add(c.name)
            for e in c.validate(state, owner):
                errors.append({"constraint": c.name, "type": c.type,
                               "error": e})
        return {"ok": not errors, "checked": len(self.constraints),
                "errors": errors}

    def remove(self, name):
        for i, c in enumerate(self.constraints):
            if c.name == name:
                return self.constraints.pop(i)
        raise DriverError(f"no constraint named {name!r}")

    def move(self, name, delta):
        """Reorder: delta -1 = up (evaluated earlier), +1 = down."""
        idx = next((i for i, c in enumerate(self.constraints)
                    if c.name == name), None)
        if idx is None:
            raise DriverError(f"no constraint named {name!r}")
        new = min(max(idx + int(delta), 0), len(self.constraints) - 1)
        self.constraints.insert(new, self.constraints.pop(idx))
        return new

    def __len__(self):
        return len(self.constraints)

    @property
    def names(self):
        return [c.name for c in self.constraints]

    def evaluate(self, state, owner, frame=0.0, fps=24.0):
        """New state with the stack applied to ``owner`` (input untouched)."""
        out = _norm_state(copy.deepcopy(state))
        if owner not in out:
            out[owner] = _blank()
        for c in self.constraints:
            c.apply(out, owner, frame, fps)
        return out

    def duplicate(self, name, new_name=None):
        """Copy a constraint (Blender Copy Constraint) below the original."""
        import copy as _copy
        for i, c in enumerate(self.constraints):
            if c.name == name:
                clone = _copy.deepcopy(c)
                clone.name = new_name or f"{name}.copy"
                self.constraints.insert(i + 1, clone)
                return clone
        raise DriverError(f"no constraint named {name!r}")

    def bake(self, state, owner, frames, fps=24.0):
        """Bake the stack over ``frames``: {frame: owner entry} with the
        constraint result per frame (input state untouched)."""
        return {frame: self.evaluate(state, owner, frame, fps)[owner]
                for frame in frames}

    def to_dict(self):
        return {"constraints": [c.to_dict() for c in self.constraints]}

    @classmethod
    def from_dict(cls, d):
        return cls([constraint_from_dict(c) for c in d.get("constraints", ())])


def cheat_sheet():
    return ("constraints: ConstraintStack([CopyLocation('Hero',offset=(0,0,2)),"
            "LimitLocation(z=(0.5,3))]).evaluate(state,'Camera'); types: "
            + ", ".join(sorted(_TYPES)) + "; influence/mute per constraint, stack.validate(state,owner) ""reports all errors, CopyLocation.maintain_offset / ""ChildOf.switch_parent(keep_transform=True) avoid jumps, "
            "stack order matters, move(name,-1) reorders.")
