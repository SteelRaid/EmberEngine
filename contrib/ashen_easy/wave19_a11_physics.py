"""Wave19 A11: rigid joints + stable stacking + CCD + colliding particles.

Self-contained layer (freeze-safe: no shared module is edited).  It fixes
the three honest limits documented in physics.py -- no continuous
collision detection, stacking beyond simple impulse, particles that only
know a ground plane -- and carries the full joints.py constraint set
inside the same solver so joints, stacks and fast bodies interact::

    from wave19_a11_physics import World, hinge, spring, ParticleSystem

    world = World()                       # Z-up, gravity -9.81, ground z=0
    for i in range(6):                    # a tower that actually sleeps
        world.box((0, 0, 0.51 + i * 1.02), size=(1, 1, 1), friction=0.6)
    bullet = world.ball((-4, 0, 2), radius=0.12, velocity=(140, 0, 0),
                        gravity_scale=0)  # CCD auto-on: cannot tunnel
    world.add_static_box((2, 0, 2), size=(0.08, 4, 4), name="thin_wall")
    door = world.box((3, 3, 1), size=(1.6, 0.1, 2))
    hinge(world, door, pivot=(2.2, 3, 1), axis=(0, 0, 1),
          limits=(0, 110), motor_speed=45)
    world.bake(duration=3, fps=60)

    sparks = ParticleSystem(origin=(0, 0, 3), rate=300, seed=1)
    sparks.step(1 / 60, world=world)      # particles hit crates/walls too

Solver: semi-implicit Euler, swept CCD (sphere/AABB vs plane, AABB,
sphere; relative-motion vs dynamic bodies) with time-of-impact advance
and up to 4 bounces per substep, sequential-impulse contacts with
Coulomb friction + slop + restitution threshold, positional joint
projection interleaved with contact iterations, and island sleeping
(union-find over contacts+joints; a whole stack sleeps together and
wakes together).  Deterministic, stdlib only.

Honest limits: collision shapes are spheres / axis-aligned boxes
(rotation is visual, as in physics.py -- no torque/inertia tensor, so
joints constrain centres and a stack cannot tip from an off-centre
load); CCD vs a dynamic body treats it as static at its substep-start
pose (relative sweep, so head-on fast bodies are still caught);
particle-particle is positional repulsion, not SPH pressure.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

__all__ = [
    "World", "Body", "Collision", "Plane", "StaticBox", "StaticSphere",
    "Joint", "hinge", "slider", "spring", "point", "fixed", "distance",
    "rope", "piston", "generic", "generic_spring", "motor",
    "Particle", "ParticleSystem", "cheat_sheet",
]

Vec = tuple


# ---------------------------------------------------------------- helpers
def _vec(value, name="vector"):
    try:
        x, y, z = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be three numbers, got {value!r}") from exc
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return (x, y, z)


def _num(value, name, lo=None, hi=None):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if lo is not None and value < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value}")
    return value


def _range(value, name, lo=None):
    if isinstance(value, (int, float)):
        value = (value, value)
    try:
        a, b = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number or (low, high)") from exc
    if not (math.isfinite(a) and math.isfinite(b)) or b < a:
        raise ValueError(f"{name} must be finite with low <= high, got {value!r}")
    if lo is not None and a < lo:
        raise ValueError(f"{name} must be >= {lo}")
    return (a, b)


def _add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])
def _len(a): return math.sqrt(_dot(a, a))
def _clamp(v, lo, hi): return lo if v < lo else hi if v > hi else v


def _unit(a, name="direction"):
    a = _vec(a, name)
    n = _len(a)
    if n < 1e-12:
        raise ValueError(f"{name} must have nonzero length, got {a!r}")
    return _mul(a, 1.0 / n)


def _basis(axis):
    helper = (0, 0, 1) if abs(axis[2]) < 0.9 else (1, 0, 0)
    u = _unit(_cross(axis, helper), "basis")
    return u, _cross(axis, u)


def _limits(value, name="limits"):
    if value is None:
        return None
    try:
        lo, hi = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be (low, high) or None, got {value!r}") from exc
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
        raise ValueError(f"{name} must be finite with low <= high, got {value!r}")
    return (lo, hi)


# ---------------------------------------------------------------- statics
@dataclass(frozen=True)
class Plane:
    normal: Vec = (0.0, 0.0, 1.0)
    offset: float = 0.0
    name: str = "plane"

    def __post_init__(self):
        object.__setattr__(self, "normal", _unit(self.normal, "normal"))
        object.__setattr__(self, "offset", _num(self.offset, "offset"))

    @classmethod
    def ground(cls, z=0.0):
        return cls((0, 0, 1), float(z), "ground")


@dataclass(frozen=True)
class StaticBox:
    center: Vec
    half_extents: Vec
    name: str = "box"

    def __post_init__(self):
        object.__setattr__(self, "center", _vec(self.center, "center"))
        h = _vec(self.half_extents, "half_extents")
        if any(v <= 0 for v in h):
            raise ValueError("half_extents must be positive")
        object.__setattr__(self, "half_extents", h)

    @classmethod
    def from_size(cls, center, size, name="box"):
        s = _vec(size, "size")
        return cls(center, tuple(v / 2 for v in s), name)


@dataclass(frozen=True)
class StaticSphere:
    center: Vec
    radius: float
    name: str = "sphere"

    def __post_init__(self):
        object.__setattr__(self, "center", _vec(self.center, "center"))
        object.__setattr__(self, "radius", _num(self.radius, "radius", lo=1e-9))


@dataclass(frozen=True)
class Collision:
    body: str
    other: str
    normal: Vec
    impact_speed: float
    point: Vec
    ccd: bool = False          # True when found by the swept test


# ---------------------------------------------------------------- body
@dataclass
class Body:
    position: Vec
    velocity: Vec = (0.0, 0.0, 0.0)
    shape: str = "sphere"                    # "sphere" | "box"
    radius: float = 0.5
    half_extents: Vec = (0.5, 0.5, 0.5)
    mass: float = 1.0
    bounciness: float = 0.3
    friction: float = 0.5
    drag: float = 0.0
    gravity_scale: float = 1.0
    angular_velocity: Vec = (0.0, 0.0, 0.0)  # deg/s, visual
    rotation: Vec = (0.0, 0.0, 0.0)          # deg
    ccd: object = None                       # None=auto, True/False force
    name: str = "body"
    sleeping: bool = field(default=False, init=False)
    _sleep_timer: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self):
        self.position = _vec(self.position, "position")
        self.velocity = _vec(self.velocity, "velocity")
        self.angular_velocity = _vec(self.angular_velocity, "angular_velocity")
        self.rotation = _vec(self.rotation, "rotation")
        if self.shape not in ("sphere", "box"):
            raise ValueError("shape must be 'sphere' or 'box'")
        self.radius = _num(self.radius, "radius", lo=1e-9)
        h = _vec(self.half_extents, "half_extents")
        if any(v <= 0 for v in h):
            raise ValueError("half_extents must be positive")
        self.half_extents = h
        self.mass = _num(self.mass, "mass", lo=1e-9)
        self.bounciness = _num(self.bounciness, "bounciness", 0, 1)
        self.friction = _num(self.friction, "friction", 0, 1)
        self.drag = _num(self.drag, "drag", lo=0)
        self.gravity_scale = _num(self.gravity_scale, "gravity_scale")
        if self.ccd is not None:
            self.ccd = bool(self.ccd)

    @property
    def speed(self): return _len(self.velocity)
    @property
    def inverse_mass(self): return 0.0 if self.sleeping else 1.0 / self.mass
    @property
    def min_extent(self):
        return self.radius if self.shape == "sphere" else min(self.half_extents)

    def extent_along(self, normal):
        if self.shape == "sphere":
            return self.radius
        return sum(abs(normal[i]) * self.half_extents[i] for i in range(3))

    def apply_impulse(self, impulse):
        self.wake()
        self.velocity = _add(self.velocity,
                             _mul(_vec(impulse, "impulse"), 1.0 / self.mass))
        return self

    def wake(self):
        self.sleeping = False
        self._sleep_timer = 0.0
        return self

    def snapshot(self):
        return {"name": self.name, "position": self.position,
                "velocity": self.velocity, "rotation": self.rotation,
                "sleeping": self.sleeping}


# ---------------------------------------------------------------- joints
@dataclass
class Joint:
    """One rigid-body constraint.  Build via hinge()/slider()/... below.

    kind: hinge|slider|spring|point|fixed|distance|piston|generic|
    generic_spring|motor.  ``b=None`` + ``anchor`` = world-fixed.
    ``break_force`` (N) applies to every kind: past it, ``broken=True``
    and the joint stops constraining (check ``break_load``)."""
    kind: str
    a: object
    b: object = None
    anchor: Vec = None
    axis: Vec = (0.0, 0.0, 1.0)
    limits: object = None            # hinge deg / slider+piston m
    motor_speed: float = 0.0         # hinge deg/s, slider m/s, motor speed
    motor_strength: float = None     # accel cap (None = instant)
    stiffness: object = 50.0         # spring N/m (generic_spring: per-axis)
    damping: object = 0.0
    rest_length: float = None        # spring / point length
    min_length: float = None         # distance
    max_length: float = None         # distance / rope
    cone_deg: float = None           # point
    cone_axis: Vec = None
    spin_speed: float = 0.0          # piston deg/s
    spin_limits: object = None
    linear_limits: object = None     # generic: (x,y,z) of (lo,hi)/None
    angular_limits: object = None
    mode: str = "linear"             # motor: linear|angular
    break_force: float = None
    name: str = "joint"
    broken: bool = field(default=False, init=False)
    break_load: float = field(default=0.0, init=False)
    load: float = field(default=0.0, init=False)
    angle: float = field(default=0.0, init=False)   # piston twist, deg

    def __post_init__(self):
        if self.b is not None and self.b is self.a:
            raise ValueError("a joint needs two different bodies "
                             "(or one body + anchor=/pivot=)")
        if self.b is None:
            if self.anchor is None:
                if self.kind in ("slider", "piston", "fixed", "generic",
                                 "generic_spring", "motor"):
                    self.anchor = self.a.position
                else:
                    raise ValueError("pass a second body, or anchor=/pivot= "
                                     "for a world-fixed joint")
            self.anchor = _vec(self.anchor, "anchor")
        elif self.anchor is not None:
            raise ValueError("pass either a second body or anchor=/pivot=, not both")
        self.axis = _unit(self.axis, "axis")
        self.limits = _limits(self.limits)
        self.spin_limits = _limits(self.spin_limits, "spin_limits")
        if self.break_force is not None:
            self.break_force = _num(self.break_force, "break_force", lo=1e-9)
        rel = self._rel()
        self._rel0 = rel
        _base = self.b.rotation if self.b else (0.0, 0.0, 0.0)
        self._fixed_rot = tuple(self.a.rotation[i] - _base[i] for i in range(3))
        self._rot0 = self.a.rotation
        if self.kind == "hinge":
            self._axial = _dot(rel, self.axis)
            radial = _sub(rel, _mul(self.axis, self._axial))
            self._radius = _len(radial)
            if self._radius < 1e-9:
                raise ValueError("hinge body centre lies on the hinge axis; "
                                 "offset the body or move the pivot")
            self._u, self._v = _basis(self.axis)
            self._angle0 = self._hinge_angle(rel)
        if self.kind in ("slider", "piston"):
            self._along0 = _dot(rel, self.axis)
            self._perp = _sub(rel, _mul(self.axis, self._along0))
        if self.kind in ("spring", "point") and self.rest_length is None:
            self.rest_length = _len(rel)
            if self.rest_length < 1e-9:
                raise ValueError(f"{self.kind} joint length is zero; offset "
                                 "the body or pass rest_length=/length=")
        if self.kind == "distance":
            if self.min_length is None and self.max_length is None:
                raise ValueError("distance joint needs min_length and/or "
                                 "max_length (point() = fixed length)")
            if (self.min_length is not None and self.max_length is not None
                    and self.min_length > self.max_length):
                raise ValueError("min_length must be <= max_length")
        if self.kind == "point":
            if self.cone_axis is None and _len(rel) > 1e-12:
                self.cone_axis = _mul(rel, 1.0 / _len(rel))
            elif self.cone_axis is not None:
                self.cone_axis = _unit(self.cone_axis, "cone_axis")
        if self.kind in ("generic",):
            self.linear_limits = self._axis_limits(self.linear_limits,
                                                   "linear_limits")
            self.angular_limits = self._axis_limits(self.angular_limits,
                                                    "angular_limits")
        if self.kind == "generic_spring":
            self.stiffness = self._axis_nums(self.stiffness, "stiffness")
            self.damping = self._axis_nums(self.damping, "damping")
        if self.kind == "motor" and self.mode not in ("linear", "angular"):
            raise ValueError("motor mode must be 'linear' or 'angular'")

    @staticmethod
    def _axis_limits(value, name):
        if value is None:
            return (None, None, None)
        items = list(value)
        if len(items) != 3:
            raise ValueError(f"{name} must have 3 entries (x, y, z)")
        return tuple(_limits(v, f"{name}[{i}]") for i, v in enumerate(items))

    @staticmethod
    def _axis_nums(value, name):
        if isinstance(value, (int, float)):
            value = (value, value, value)
        items = list(value)
        if len(items) != 3:
            raise ValueError(f"{name} must have 3 entries (x, y, z)")
        return tuple(_num(v, f"{name}[{i}]", lo=0) for i, v in enumerate(items))

    # -- shared -----------------------------------------------------------
    def _rel(self):
        origin = self.anchor if self.b is None else self.b.position
        return _sub(self.a.position, origin)

    def _inv_sum(self):
        return 1.0 / self.a.mass + (1.0 / self.b.mass if self.b else 0.0)

    def _wake(self):
        self.a.wake()
        if self.b is not None:
            self.b.wake()

    def _move(self, delta):
        inv = self._inv_sum()
        self.a.position = _add(self.a.position,
                               _mul(delta, (1.0 / self.a.mass) / inv))
        if self.b is not None:
            self.b.position = _sub(self.b.position,
                                   _mul(delta, (1.0 / self.b.mass) / inv))

    def _check_break(self, load):
        self.load = max(self.load, load)
        if (not self.broken and self.break_force is not None
                and load > self.break_force):
            self.broken = True
            self.break_load = load
        return self.broken

    def _project(self, delta, dt, kill_dirs=()):
        correction = _len(delta)
        if correction == 0.0:
            return True
        if self._check_break(correction / (self._inv_sum() * dt * dt)):
            return False
        self._wake()
        self._move(delta)
        share_a = (1.0 / self.a.mass) / self._inv_sum()
        for direction in kill_dirs:
            rel_v = _sub(self.a.velocity,
                         self.b.velocity if self.b else (0.0, 0.0, 0.0))
            vn = _dot(rel_v, direction)
            self.a.velocity = _sub(self.a.velocity, _mul(direction, vn * share_a))
            if self.b is not None:
                self.b.velocity = _add(self.b.velocity,
                                       _mul(direction, vn * (1.0 - share_a)))
        return True

    # -- readouts ---------------------------------------------------------
    def _hinge_angle(self, rel):
        return math.degrees(math.atan2(_dot(rel, self._v), _dot(rel, self._u)))

    @property
    def hinge_angle(self):
        delta = self._hinge_angle(self._rel()) - self._angle0
        return (delta + 180.0) % 360.0 - 180.0

    @property
    def travel(self):
        return _dot(self._rel(), self.axis) - self._along0

    @property
    def length(self):
        return _len(self._rel())

    @property
    def taut(self):
        return (self.max_length is not None
                and self.length >= self.max_length - 1e-9)

    def spring_force(self):
        rel = self._rel()
        length = _len(rel)
        if length < 1e-12:
            return 0.0
        direction = _mul(rel, 1.0 / length)
        rel_v = _sub(self.a.velocity,
                     self.b.velocity if self.b else (0.0, 0.0, 0.0))
        return (float(self.stiffness) * (length - self.rest_length)
                + float(self.damping) * _dot(rel_v, direction))

    # -- solver hooks -----------------------------------------------------
    def apply_forces(self, dt):
        if self.broken:
            return
        kind = self.kind
        if kind == "spring":
            rel = self._rel()
            length = _len(rel)
            if length < 1e-12:
                return
            load = self.spring_force()
            if self._check_break(abs(load)) or load == 0.0:
                return
            self._wake()
            impulse = _mul(rel, -load * dt / length)
            self.a.velocity = _add(self.a.velocity, _mul(impulse, 1.0 / self.a.mass))
            if self.b is not None:
                self.b.velocity = _sub(self.b.velocity, _mul(impulse, 1.0 / self.b.mass))
        elif kind == "generic_spring":
            off = _sub(self._rel(), self._rel0)
            rel_v = _sub(self.a.velocity,
                         self.b.velocity if self.b else (0.0, 0.0, 0.0))
            force = tuple(-self.stiffness[i] * off[i]
                          - self.damping[i] * rel_v[i] for i in range(3))
            if self._check_break(_len(force)) or force == (0.0, 0.0, 0.0):
                return
            self._wake()
            impulse = _mul(force, dt)
            self.a.velocity = _add(self.a.velocity, _mul(impulse, 1.0 / self.a.mass))
            if self.b is not None:
                self.b.velocity = _sub(self.b.velocity, _mul(impulse, 1.0 / self.b.mass))
        elif kind == "hinge" and self.motor_speed:
            self._wake()
            rel = self._rel()
            omega = _mul(self.axis, math.radians(self.motor_speed))
            desired = _cross(omega, rel)
            if self.b is not None:
                desired = _mul(desired, (1.0 / self.a.mass) / self._inv_sum())
            tangent = _unit(_cross(self.axis, rel), "tangent")
            change = _dot(desired, tangent) - _dot(self.a.velocity, tangent)
            if self.motor_strength is not None:
                cap = self.motor_strength * dt
                change = _clamp(change, -cap, cap)
            self.a.velocity = _add(self.a.velocity, _mul(tangent, change))
            if self.b is not None:
                self.b.velocity = _sub(self.b.velocity,
                                       _mul(tangent, change * self.b.mass / self.a.mass))
            self.a.angular_velocity = _mul(self.axis, self.motor_speed)
        elif kind in ("slider", "piston") and (self.motor_speed or self.spin_speed):
            self._wake()
            if self.motor_speed:
                self._drive_linear(self.axis, self.motor_speed, dt)
            if kind == "piston" and self.spin_speed:
                self.angle += self.spin_speed * dt
                hit = False
                if self.spin_limits is not None:
                    clamped = _clamp(self.angle, *self.spin_limits)
                    hit = clamped != self.angle
                    self.angle = clamped
                self.a.angular_velocity = _mul(
                    self.axis, 0.0 if hit else self.spin_speed)
        elif kind == "motor":
            self._wake()
            if self.mode == "angular":
                current = _dot(self.a.angular_velocity, self.axis)
                change = self.motor_speed - current
                if self.motor_strength is not None:
                    cap = self.motor_strength * dt
                    change = _clamp(change, -cap, cap)
                self.a.angular_velocity = _add(self.a.angular_velocity,
                                               _mul(self.axis, change))
                self.load = abs(change) / dt * self.a.mass
                self._check_break(self.load)
            else:
                self._drive_linear(self.axis, self.motor_speed, dt)

    def _drive_linear(self, axis, speed, dt):
        rel_v = _sub(self.a.velocity,
                     self.b.velocity if self.b else (0.0, 0.0, 0.0))
        change = speed - _dot(rel_v, axis)
        if self.motor_strength is not None:
            cap = self.motor_strength * dt
            change = _clamp(change, -cap, cap)
        share_a = (1.0 / self.a.mass) / self._inv_sum()
        self.a.velocity = _add(self.a.velocity, _mul(axis, change * share_a))
        if self.b is not None:
            self.b.velocity = _sub(self.b.velocity,
                                   _mul(axis, change * (1.0 - share_a)))
        self.load = abs(change) * share_a * self.a.mass / dt
        self._check_break(self.load)

    def solve(self, dt):
        if self.broken:
            return
        kind = self.kind
        rel = self._rel()
        if kind == "hinge":
            axial = _dot(rel, self.axis)
            radial = _sub(rel, _mul(self.axis, axial))
            radius = _len(radial)
            if radius < 1e-12:
                return
            target = self._hinge_angle(rel)
            if self.limits is not None:
                delta = (target - self._angle0 + 180.0) % 360.0 - 180.0
                target = self._angle0 + _clamp(delta, *self.limits)
            theta = math.radians(target)
            want = _add(_mul(self.axis, self._axial),
                        _mul(_add(_mul(self._u, math.cos(theta)),
                                  _mul(self._v, math.sin(theta))), self._radius))
            radial_dir = _mul(radial, 1.0 / radius)
            self._project(_sub(want, rel), dt, kill_dirs=(self.axis, radial_dir))
        elif kind in ("slider", "piston"):
            along = _dot(rel, self.axis)
            if self.limits is not None:
                along = self._along0 + _clamp(along - self._along0, *self.limits)
            want = _add(self._perp, _mul(self.axis, along))
            delta = _sub(want, rel)
            # kill perpendicular velocity; kill axial only at a limit
            rel_v = _sub(self.a.velocity,
                         self.b.velocity if self.b else (0.0, 0.0, 0.0))
            perp_v = _sub(rel_v, _mul(self.axis, _dot(rel_v, self.axis)))
            kill = []
            if _len(perp_v) > 1e-12:
                kill.append(_mul(perp_v, 1.0 / _len(perp_v)))
            if self.limits is not None and (
                    (self.travel <= self.limits[0] + 1e-9
                     and _dot(rel_v, self.axis) < 0)
                    or (self.travel >= self.limits[1] - 1e-9
                        and _dot(rel_v, self.axis) > 0)):
                kill.append(self.axis)
            self._project(delta, dt, kill_dirs=tuple(kill))
        elif kind == "point":
            dist = _len(rel)
            if dist < 1e-12:
                rel, dist = _mul(self.cone_axis or (0, 0, -1), 1e-9), 1e-9
            direction = _mul(rel, 1.0 / dist)
            if self.cone_deg is not None and self.cone_axis is not None:
                cosang = _clamp(_dot(direction, self.cone_axis), -1.0, 1.0)
                if math.degrees(math.acos(cosang)) > self.cone_deg:
                    perp = _sub(direction, _mul(self.cone_axis,
                                                _dot(direction, self.cone_axis)))
                    if _len(perp) > 1e-12:
                        theta = math.radians(self.cone_deg)
                        direction = _add(_mul(self.cone_axis, math.cos(theta)),
                                         _mul(_unit(perp), math.sin(theta)))
            self._project(_sub(_mul(direction, self.rest_length), rel), dt,
                          kill_dirs=(direction,))
        elif kind == "fixed":
            dirs = ((1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0))
            if self._project(_sub(self._rel0, rel), dt, kill_dirs=dirs):
                base = self.b.rotation if self.b else (0.0, 0.0, 0.0)
                offset = self._fixed_rot
                self.a.rotation = tuple((base[i] + offset[i]) % 360.0
                                        for i in range(3))
                if self.b is not None:
                    self.a.angular_velocity = self.b.angular_velocity
        elif kind == "distance":
            dist = _len(rel)
            if dist < 1e-12:
                return
            target = None
            if self.max_length is not None and dist > self.max_length:
                target = self.max_length
            elif self.min_length is not None and dist < self.min_length:
                target = self.min_length
            if target is None:
                return                      # slack rope: no force
            direction = _mul(rel, 1.0 / dist)
            self._project(_mul(direction, target - dist), dt,
                          kill_dirs=(direction,))
        elif kind == "generic":
            off = _sub(rel, self._rel0)
            want, kill = list(off), []
            for i in range(3):
                lim = self.linear_limits[i]
                if lim is not None:
                    clamped = _clamp(off[i], *lim)
                    if clamped != off[i]:
                        want[i] = clamped
                        kill.append(tuple(1.0 if j == i else 0.0 for j in range(3)))
            delta = tuple(want[i] - off[i] for i in range(3))
            if not self._project(delta, dt, kill_dirs=tuple(kill)):
                return
            rot = list(self.a.rotation)
            for i in range(3):
                lim = self.angular_limits[i]
                if lim is not None:
                    rel_rot = (rot[i] - self._rot0[i] + 180.0) % 360.0 - 180.0
                    rot[i] = (self._rot0[i] + _clamp(rel_rot, *lim)) % 360.0
            self.a.rotation = tuple(rot)
        # spring / generic_spring / motor: force-level only


def _register(world, joint):
    add = getattr(world, "add_joint", None)
    if not callable(add):
        raise ValueError("world must be a wave19_a11 World (needs add_joint)")
    return add(joint)


def _mk(kind, world, a, b, kw):
    kw.setdefault("name", kind)
    if "pivot" in kw:
        kw["anchor"] = kw.pop("pivot")
    if kind == "point" and "length" in kw:
        kw["rest_length"] = kw.pop("length")
    if kind == "motor" and "speed" in kw:
        kw["motor_speed"] = kw.pop("speed")
    if kind == "motor" and "strength" in kw:
        kw["motor_strength"] = kw.pop("strength")
    joint = Joint(kind, a, b, **kw)
    if kind == "fixed":
        base = b.rotation if b else (0.0, 0.0, 0.0)
        joint._fixed_rot = tuple(a.rotation[i] - base[i] for i in range(3))
    return _register(world, joint)


def hinge(world, a, b=None, **kw): return _mk("hinge", world, a, b, kw)
def slider(world, a, b=None, **kw): return _mk("slider", world, a, b, kw)
def spring(world, a, b=None, **kw): return _mk("spring", world, a, b, kw)
def point(world, a, b=None, **kw): return _mk("point", world, a, b, kw)
def fixed(world, a, b=None, **kw): return _mk("fixed", world, a, b, kw)
def distance(world, a, b=None, **kw): return _mk("distance", world, a, b, kw)
def piston(world, a, b=None, **kw): return _mk("piston", world, a, b, kw)
def generic(world, a, b=None, **kw): return _mk("generic", world, a, b, kw)
def generic_spring(world, a, b=None, **kw):
    return _mk("generic_spring", world, a, b, kw)
def motor(world, a, b=None, **kw): return _mk("motor", world, a, b, kw)


def rope(world, a, b=None, length=None, **kw):
    if length is None and "max_length" not in kw:
        raise ValueError("rope needs length=")
    if length is not None:
        kw["max_length"] = length
    kw.setdefault("name", "rope")
    return _mk("distance", world, a, b, kw)


# ---------------------------------------------------------------- contacts
@dataclass
class _Contact:
    a: object                 # Body (on +normal side)
    b: object                 # Body or None (static)
    normal: Vec
    penetration: float
    point: Vec
    other_name: str
    restitution: float = 0.0
    friction: float = 0.5
    _normal_impulse: float = 0.0
    _tangent_impulse: float = 0.0


class World:
    """Gravity + bodies + statics + joints.  CCD + island sleeping on."""

    def __init__(self, gravity=(0, 0, -9.81), ground_z=0.0,
                 rest_speed=0.35, sleep_speed=0.12, sleep_time=0.35,
                 iterations=14, ccd=True, baumgarte=0.08, max_bias=0.25):
        self.gravity = _vec(gravity, "gravity")
        self.rest_speed = _num(rest_speed, "rest_speed", lo=0)
        self.sleep_speed = _num(sleep_speed, "sleep_speed", lo=0)
        self.sleep_time = _num(sleep_time, "sleep_time", lo=0)
        self.iterations = max(1, int(iterations))
        self.ccd = bool(ccd)
        self.baumgarte = _num(baumgarte, 'baumgarte', lo=0, hi=1)
        self.max_bias = _num(max_bias, 'max_bias', lo=0)
        self.bodies: list[Body] = []
        self.colliders: list = []
        self.joints: list[Joint] = []
        if ground_z is not None:
            self.colliders.append(Plane.ground(ground_z))
        self.time = 0.0
        self._counter = 0
        self.stats = {"ccd_hits": 0, "ccd_bodies": 0, "contacts": 0,
                      "islands_slept": 0, "max_impact": 0.0}

    # -- construction -----------------------------------------------------
    def _name(self, name, prefix):
        self._counter += 1
        return name or f"{prefix}{self._counter}"

    def add(self, body):
        if not isinstance(body, Body):
            raise TypeError("add() needs a Body; or use ball()/box()")
        self.bodies.append(body)
        return body

    def ball(self, position, radius=0.5, velocity=(0, 0, 0), name=None, **kw):
        return self.add(Body(position, velocity, "sphere", radius=radius,
                             name=self._name(name, "ball"), **kw))

    def box(self, position, size=(1, 1, 1), velocity=(0, 0, 0), name=None, **kw):
        s = _vec(size, "size")
        return self.add(Body(position, velocity, "box",
                             half_extents=tuple(v / 2 for v in s),
                             name=self._name(name, "box"), **kw))

    def add_plane(self, normal=(0, 0, 1), offset=0.0, name="plane"):
        c = Plane(normal, offset, name); self.colliders.append(c); return c

    def add_static_box(self, center, size=(1, 1, 1), name="static_box"):
        c = StaticBox.from_size(center, size, name)
        self.colliders.append(c); return c

    def add_static_sphere(self, center, radius=0.5, name="static_sphere"):
        c = StaticSphere(center, radius, name)
        self.colliders.append(c); return c

    def add_joint(self, joint):
        for body in (joint.a, joint.b):
            if body is not None and body not in self.bodies:
                raise ValueError(f"joint body {body.name!r} is not in this "
                                 "world; add it with ball()/box() first")
        joint.a.wake()
        if joint.b is not None:
            joint.b.wake()
        self.joints.append(joint)
        return joint

    def remove_joint(self, joint):
        self.joints.remove(joint)
        return joint

    # -- CCD: swept tests -------------------------------------------------
    def _ccd_enabled(self, body, displacement):
        if not self.ccd or body.ccd is False:
            return False
        if body.ccd is True:
            return True
        return _len(displacement) > 0.5 * body.min_extent

    @staticmethod
    def _sweep_slab(pos, disp, center, half):
        """Ray vs AABB -> (t, normal) with t in [0,1], or None."""
        t_lo, t_hi, axis_hit, sign_hit = 0.0, 1.0, -1, 1.0
        for i in range(3):
            lo, hi = center[i] - half[i], center[i] + half[i]
            if abs(disp[i]) < 1e-15:
                if pos[i] < lo or pos[i] > hi:
                    return None
                continue
            t1 = (lo - pos[i]) / disp[i]
            t2 = (hi - pos[i]) / disp[i]
            sign = -1.0 if disp[i] > 0 else 1.0
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > t_lo:
                t_lo, axis_hit, sign_hit = t1, i, sign
            t_hi = min(t_hi, t2)
            if t_lo > t_hi:
                return None
        if axis_hit < 0:            # started inside: discrete solver's job
            return None
        normal = tuple(sign_hit if i == axis_hit else 0.0 for i in range(3))
        return t_lo, normal

    @staticmethod
    def _sweep_sphere(pos, disp, center, reach):
        rel = _sub(pos, center)
        a = _dot(disp, disp)
        if a < 1e-18:
            return None
        b = 2.0 * _dot(rel, disp)
        c = _dot(rel, rel) - reach * reach
        if c <= 0:                  # already overlapping
            return None
        disc = b * b - 4 * a * c
        if disc < 0:
            return None
        t = (-b - math.sqrt(disc)) / (2 * a)
        if t < 0 or t > 1:
            return None
        hit = _add(pos, _mul(disp, t))
        return t, _mul(_sub(hit, center), 1.0 / reach)

    def _sweep(self, body, disp):
        """Earliest TOI over statics + dynamic bodies. -> (t, normal, name, other)"""
        best = None

        def consider(hit, name, other=None):
            nonlocal best
            if hit is not None and (best is None or hit[0] < best[0]):
                best = (hit[0], hit[1], name, other)

        for c in self.colliders:
            if isinstance(c, Plane):
                dist = _dot(body.position, c.normal) - c.offset \
                    - body.extent_along(c.normal)
                denom = _dot(disp, c.normal)
                if dist > 0 and denom < -1e-15:
                    t = -dist / denom
                    if 0 <= t <= 1:
                        consider((t, c.normal), c.name)
            elif isinstance(c, StaticSphere):
                if body.shape == "sphere":
                    consider(self._sweep_sphere(body.position, disp, c.center,
                                                body.radius + c.radius), c.name)
                else:
                    half = tuple(body.half_extents[i] + c.radius for i in range(3))
                    consider(self._sweep_slab(body.position, disp, c.center, half),
                             c.name)
            elif isinstance(c, StaticBox):
                if body.shape == "sphere":
                    half = tuple(c.half_extents[i] + body.radius for i in range(3))
                else:
                    half = tuple(c.half_extents[i] + body.half_extents[i]
                                 for i in range(3))
                consider(self._sweep_slab(body.position, disp, c.center, half),
                         c.name)
        swept_lo = tuple(min(body.position[k], body.position[k] + disp[k])
                         - body.extent_along(tuple(1.0 if i == k else 0.0
                                                   for i in range(3)))
                         for k in range(3))
        swept_hi = tuple(max(body.position[k], body.position[k] + disp[k])
                         + body.extent_along(tuple(1.0 if i == k else 0.0
                                                   for i in range(3)))
                         for k in range(3))
        for other in self.bodies:
            if other is body:
                continue
            o_half = (other.radius,) * 3 if other.shape == "sphere" \
                else other.half_extents
            if any(other.position[k] + o_half[k] < swept_lo[k]
                   or other.position[k] - o_half[k] > swept_hi[k]
                   for k in range(3)):
                continue
            rel_disp = _sub(disp, _mul(other.velocity, 0.0))  # start-pose sweep
            if body.shape == "sphere" and other.shape == "sphere":
                consider(self._sweep_sphere(body.position, rel_disp,
                                            other.position,
                                            body.radius + other.radius),
                         other.name, other)
            elif body.shape == "sphere" and other.shape == "box":
                half = tuple(other.half_extents[i] + body.radius for i in range(3))
                consider(self._sweep_slab(body.position, rel_disp,
                                          other.position, half),
                         other.name, other)
            elif body.shape == "box" and other.shape == "sphere":
                half = tuple(body.half_extents[i] + other.radius for i in range(3))
                consider(self._sweep_slab(body.position, rel_disp,
                                          other.position, half),
                         other.name, other)
            else:
                half = tuple(body.half_extents[i] + other.half_extents[i]
                             for i in range(3))
                consider(self._sweep_slab(body.position, rel_disp,
                                          other.position, half),
                         other.name, other)
        return best

    def _move_ccd(self, body, dt, events):
        remaining = 1.0
        for _ in range(4):
            if remaining <= 1e-9:
                return
            disp = _mul(body.velocity, dt * remaining)
            hit = self._sweep(body, disp)
            if hit is None:
                body.position = _add(body.position, disp)
                return
            t, normal, name, other = hit
            body.position = _add(body.position, _mul(disp, max(0.0, t - 1e-9)))
            vn = _dot(body.velocity, normal)
            if vn < 0:
                impact = -vn
                rest = 0.0 if impact <= self.rest_speed else body.bounciness
                if other is not None and not other.sleeping:
                    # momentum exchange along the normal (equal-treatment)
                    rel = _dot(_sub(body.velocity, other.velocity), normal)
                    if rel < 0:
                        j = -(1 + rest) * rel / (1.0 / body.mass
                                                 + 1.0 / other.mass)
                        body.velocity = _add(body.velocity,
                                             _mul(normal, j / body.mass))
                        other.velocity = _sub(other.velocity,
                                              _mul(normal, j / other.mass))
                        other.wake()
                else:
                    if other is not None and impact > self.sleep_speed:
                        other.wake()
                    v = _sub(body.velocity, _mul(normal, (1 + rest) * vn))
                    tangent = _sub(v, _mul(normal, _dot(v, normal)))
                    body.velocity = _sub(v, _mul(tangent, body.friction))
                events.append(Collision(body.name, name, normal, impact,
                                        body.position, ccd=True))
                self.stats["ccd_hits"] += 1
                self.stats["max_impact"] = max(self.stats["max_impact"], impact)
            remaining *= (1.0 - t)
        # still moving after 4 bounces: finish discretely (documented cap)
        body.position = _add(body.position, _mul(body.velocity, dt * remaining))

    # -- discrete contacts ------------------------------------------------
    def _contact_static(self, b, c):
        if isinstance(c, Plane):
            depth = c.offset + b.extent_along(c.normal) - _dot(b.position, c.normal)
            if depth <= 0:
                return None
            return _Contact(b, None, c.normal, depth,
                            _sub(b.position, _mul(c.normal,
                                                  b.extent_along(c.normal))),
                            c.name)
        if isinstance(c, StaticSphere):
            return self._contact_sphere(b, c.center, c.radius, c.name, None)
        if isinstance(c, StaticBox):
            if b.shape == "sphere":
                return self._contact_sphere_box(b, c.center, c.half_extents,
                                                c.name, None)
            return self._contact_box_box(b, c.center, c.half_extents, c.name, None)
        raise TypeError(f"unknown collider {c!r}")

    def _contact_sphere(self, b, center, radius, name, other):
        if b.shape == "box":
            # sphere centre vs this box, normal flipped to point at the box
            closest = tuple(_clamp(center[i], b.position[i] - b.half_extents[i],
                                   b.position[i] + b.half_extents[i])
                            for i in range(3))
            delta = _sub(closest, center)
            dist = _len(delta)
            if dist >= radius:
                return None
            normal = _mul(delta, 1 / dist) if dist > 1e-12 else (0.0, 0.0, 1.0)
            return _Contact(b, other, normal, radius - dist, closest, name)
        delta = _sub(b.position, center)
        dist, reach = _len(delta), b.radius + radius
        if dist >= reach:
            return None
        normal = _mul(delta, 1 / dist) if dist > 1e-12 else (0.0, 0.0, 1.0)
        return _Contact(b, other, normal, reach - dist,
                        _add(center, _mul(normal, radius)), name)

    def _contact_sphere_box(self, b, center, half, name, other):
        closest = tuple(_clamp(b.position[i], center[i] - half[i],
                               center[i] + half[i]) for i in range(3))
        delta = _sub(b.position, closest)
        dist = _len(delta)
        if dist > 1e-12:
            if dist >= b.radius:
                return None
            return _Contact(b, other, _mul(delta, 1 / dist), b.radius - dist,
                            closest, name)
        gaps = [half[i] - abs(b.position[i] - center[i]) for i in range(3)]
        axis = min(range(3), key=lambda i: gaps[i])
        sign = 1.0 if b.position[axis] >= center[axis] else -1.0
        normal = tuple(sign if i == axis else 0.0 for i in range(3))
        return _Contact(b, other, normal, gaps[axis] + b.radius, b.position, name)

    def _contact_box_box(self, b, center, half, name, other):
        overlap = [b.half_extents[i] + half[i] - abs(b.position[i] - center[i])
                   for i in range(3)]
        if min(overlap) <= 0:
            return None
        axis = min(range(3), key=lambda i: overlap[i])
        sign = 1.0 if b.position[axis] >= center[axis] else -1.0
        normal = tuple(sign if i == axis else 0.0 for i in range(3))
        return _Contact(b, other, normal, overlap[axis], b.position, name)

    def _contact_pair(self, a, b):
        if a.shape == "sphere" and b.shape == "sphere":
            return self._contact_sphere(a, b.position, b.radius, b.name, b)
        if a.shape == "sphere" and b.shape == "box":
            return self._contact_sphere_box(a, b.position, b.half_extents,
                                            b.name, b)
        if a.shape == "box" and b.shape == "sphere":
            hit = self._contact_sphere_box(b, a.position, a.half_extents,
                                           a.name, a)
            return hit
        return self._contact_box_box(a, b.position, b.half_extents, b.name, b)

    def _collect_contacts(self):
        contacts = []
        for b in self.bodies:
            for c in self.colliders:
                hit = self._contact_static(b, c)
                if hit:
                    contacts.append(hit)
        bounds = [(b.radius,) * 3 if b.shape == "sphere" else b.half_extents
                  for b in self.bodies]
        for i, a in enumerate(self.bodies):
            for j in range(i + 1, len(self.bodies)):
                b = self.bodies[j]
                if a.sleeping and b.sleeping:
                    continue
                if any(abs(a.position[k] - b.position[k])
                       > bounds[i][k] + bounds[j][k] for k in range(3)):
                    continue
                hit = self._contact_pair(a, b)
                if hit:
                    contacts.append(hit)
        for hit in contacts:
            a, b = hit.a, hit.b
            rel_v = _sub(a.velocity, b.velocity if b else (0.0, 0.0, 0.0))
            impact = -_dot(rel_v, hit.normal)
            hit.restitution = 0.0
            if impact > self.rest_speed:
                hit.restitution = (a.bounciness if b is None
                                   else (a.bounciness + b.bounciness) / 2)
            hit.friction = math.sqrt(a.friction
                                     * (b.friction if b else a.friction))
            hit._impact = impact
        return contacts

    def _solve_contact(self, hit, dt):
        a, b, normal = hit.a, hit.b, hit.normal
        inv_a = a.inverse_mass
        inv_b = b.inverse_mass if b else 0.0
        inv_sum = inv_a + inv_b
        if inv_sum == 0:
            return
        # wake a sleeping partner only on a real impact
        rel_v = _sub(a.velocity, b.velocity if b else (0.0, 0.0, 0.0))
        vn = _dot(rel_v, normal)
        if b is not None and (a.sleeping or b.sleeping) and -vn > 0.5:
            a.wake(); b.wake()
            inv_a, inv_b = 1.0 / a.mass, 1.0 / b.mass
            inv_sum = inv_a + inv_b
        # normal impulse with restitution target + Baumgarte bias, clamped
        slop = 0.001
        bias = min(self.max_bias, self.baumgarte / dt * max(0.0, hit.penetration - slop))
        target = max(bias, hit.restitution * hit._impact
                     if hit._impact > 0 else 0.0)
        lam = (target - vn) / inv_sum
        new_total = max(0.0, hit._normal_impulse + lam)
        lam = new_total - hit._normal_impulse
        hit._normal_impulse = new_total
        a.velocity = _add(a.velocity, _mul(normal, lam * inv_a))
        if b is not None:
            b.velocity = _sub(b.velocity, _mul(normal, lam * inv_b))
        # Coulomb friction, clamped by mu * normal impulse
        rel_v = _sub(a.velocity, b.velocity if b else (0.0, 0.0, 0.0))
        tangent = _sub(rel_v, _mul(normal, _dot(rel_v, normal)))
        tlen = _len(tangent)
        if tlen > 1e-12:
            tangent = _mul(tangent, 1.0 / tlen)
            lam_t = -tlen / inv_sum
            max_friction = hit.friction * hit._normal_impulse
            new_t = _clamp(hit._tangent_impulse + lam_t,
                           -max_friction, max_friction)
            lam_t = new_t - hit._tangent_impulse
            hit._tangent_impulse = new_t
            a.velocity = _add(a.velocity, _mul(tangent, lam_t * inv_a))
            if b is not None:
                b.velocity = _sub(b.velocity, _mul(tangent, lam_t * inv_b))

    def _project_contact(self, hit):
        """Positional split: remove penetration beyond slop (stacking)."""
        a, b = hit.a, hit.b
        inv_a = 0.0 if a.sleeping else 1.0 / a.mass
        inv_b = (0.0 if b.sleeping else 1.0 / b.mass) if b else 0.0
        inv_sum = inv_a + inv_b
        if inv_sum == 0:
            return
        # recompute penetration cheaply from stored value is stale after
        # joint moves; use stored depth with 80% correction per pass
        push = max(0.0, hit.penetration - 0.0005)
        a.position = _add(a.position, _mul(hit.normal, push * inv_a / inv_sum))
        if b is not None:
            b.position = _sub(b.position, _mul(hit.normal, push * inv_b / inv_sum))
        hit.penetration *= 0.2

    # -- sleeping islands ---------------------------------------------------
    def _update_sleep(self, contacts, dt):
        parent = {id(b): id(b) for b in self.bodies}
        by_id = {id(b): b for b in self.bodies}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            parent[find(x)] = find(y)

        supported = set()
        for hit in contacts:
            supported.add(id(hit.a))
            if hit.b is not None:
                supported.add(id(hit.b))
                union(id(hit.a), id(hit.b))
        for joint in self.joints:
            if not joint.broken and joint.b is not None:
                union(id(joint.a), id(joint.b))
        islands = {}
        for b in self.bodies:
            islands.setdefault(find(id(b)), []).append(b)
        for members in islands.values():
            if all(b.sleeping for b in members):
                continue
            calm = all(b.speed <= self.sleep_speed
                       and _len(b.angular_velocity) <= 5.0
                       and (id(b) in supported or len(members) > 1)
                       for b in members)
            # a lone airborne body never sleeps; a jointed island may
            jointed = any(not j.broken and j.a in members for j in self.joints)
            if calm and (any(id(b) in supported for b in members) or jointed):
                for b in members:
                    b._sleep_timer += dt
                if all(b._sleep_timer >= self.sleep_time for b in members):
                    for b in members:
                        b.velocity = (0.0, 0.0, 0.0)
                        b.angular_velocity = (0.0, 0.0, 0.0)
                        b.sleeping = True
                    self.stats["islands_slept"] += 1
            else:
                for b in members:
                    if b.speed > self.sleep_speed:
                        b._sleep_timer = 0.0

    # -- stepping -----------------------------------------------------------
    def step(self, dt, substeps=1):
        dt = _num(dt, "dt", lo=1e-9)
        substeps = int(substeps)
        if substeps < 1:
            raise ValueError("substeps must be >= 1")
        events = []
        for _ in range(substeps):
            events.extend(self._step(dt / substeps))
        self.time += dt
        return events

    def _step(self, dt):
        events = []
        prev_pos = {id(b): b.position for b in self.bodies}
        for joint in self.joints:
            joint.load = 0.0
            joint.apply_forces(dt)
        for b in self.bodies:
            if b.sleeping:
                continue
            b.velocity = _add(b.velocity, _mul(self.gravity,
                                               b.gravity_scale * dt))
            if b.drag:
                b.velocity = _mul(b.velocity, math.exp(-b.drag * dt))
            disp = _mul(b.velocity, dt)
            if self._ccd_enabled(b, disp):
                self.stats["ccd_bodies"] += 1
                self._move_ccd(b, dt, events)
            else:
                b.position = _add(b.position, disp)
            b.rotation = tuple((b.rotation[i] + b.angular_velocity[i] * dt)
                               % 360.0 for i in range(3))
        contacts = self._collect_contacts()
        self.stats["contacts"] += len(contacts)
        for hit in contacts:
            if hit._impact > self.rest_speed:
                events.append(Collision(hit.a.name, hit.other_name,
                                        hit.normal, hit._impact, hit.point))
                self.stats["max_impact"] = max(self.stats["max_impact"],
                                               hit._impact)
        for _ in range(self.iterations):
            for hit in contacts:
                self._solve_contact(hit, dt)
            for joint in self.joints:
                joint.solve(dt)
        for _ in range(6):
            for hit in self._collect_contacts():
                self._project_contact(hit)
            for joint in self.joints:
                joint.solve(dt)
        # PBD velocity update for slow contacted bodies: kills the
        # resting-stack limit cycle (position held by projection while
        # velocity keeps re-accumulating gravity).  Fast bodies keep
        # their impulse velocity, so bounces are untouched.
        contacted = set()
        for hit in contacts:
            contacted.add(id(hit.a))
            if hit.b is not None:
                contacted.add(id(hit.b))
        for b in self.bodies:
            if b.sleeping or id(b) not in contacted or b.speed >= 1.0:
                continue
            v_pos = _mul(_sub(b.position, prev_pos[id(b)]), 1.0 / dt)
            if _len(v_pos) < b.speed:
                b.velocity = v_pos
        self._update_sleep(contacts, dt)
        return events

    def bake(self, duration=2.0, fps=24, substeps=1):
        duration = _num(duration, "duration", lo=0)
        fps = _num(fps, "fps", lo=1e-9)
        frames = [self._frame()]
        for _ in range(round(duration * fps)):
            self.step(1.0 / fps, substeps=substeps)
            frames.append(self._frame())
        return frames

    def _frame(self):
        return {"time": self.time,
                "bodies": {b.name: b.position for b in self.bodies},
                "rotations": {b.name: b.rotation for b in self.bodies},
                "sleeping": {b.name: b.sleeping for b in self.bodies}}


# ---------------------------------------------------------------- particles
@dataclass
class Particle:
    position: Vec
    velocity: Vec
    age: float = 0.0
    lifetime: float = 1.0
    size: float = 0.05
    color: str = "#ffffff"
    stretch: float = 1.0
    phase: float = 0.0

    @property
    def alive(self): return self.age < self.lifetime

    @property
    def alpha(self):
        t = self.age / self.lifetime if self.lifetime else 1.0
        return _clamp(min(t / 0.05 if t < 0.05 else 1.0,
                          (1 - t) / 0.25 if t > 0.75 else 1.0), 0.0, 1.0)


@dataclass
class ParticleSystem:
    """Deterministic emitter whose particles collide with the world:
    static plane/box/sphere, dynamic bodies (one-way, or two-way impulse
    with ``two_way=True``), and optionally each other (spatial-hash
    positional repulsion, ``collide_particles=True``)."""
    origin: Vec = (0.0, 0.0, 0.0)
    rate: float = 120.0
    lifetime: object = (0.8, 1.6)
    speed: object = (2.0, 5.0)
    direction: Vec = (0.0, 0.0, 1.0)
    spread_degrees: float = 25.0
    gravity: Vec = (0.0, 0.0, -9.81)
    drag: float = 0.0
    wind: Vec = (0.0, 0.0, 0.0)
    size: object = (0.03, 0.07)
    color: str = "#ffffff"
    spawn_box: Vec = (0.0, 0.0, 0.0)
    max_particles: int = 5000
    seed: int = 0
    bounce: float = 0.45
    friction: float = 0.25
    ground_action: str = "bounce"     # bounce|rest|kill|none (no world)
    ground_z: object = 0.0
    stretch: float = 1.0
    sway: float = 0.0
    sway_frequency: float = 1.6
    collide_particles: bool = False
    particle_radius: float = 0.05
    two_way: bool = False
    particle_mass: float = 0.01
    particles: list = field(default_factory=list, init=False)
    collisions: int = field(default=0, init=False)
    _rng: object = field(default=None, init=False, repr=False)
    _carry: float = field(default=0.0, init=False, repr=False)
    time: float = field(default=0.0, init=False)

    def __post_init__(self):
        self.origin = _vec(self.origin, "origin")
        self.direction = _unit(self.direction, "direction")
        self.gravity = _vec(self.gravity, "gravity")
        self.wind = _vec(self.wind, "wind")
        self.spawn_box = _vec(self.spawn_box, "spawn_box")
        if any(v < 0 for v in self.spawn_box):
            raise ValueError("spawn_box half-extents must be >= 0")
        self.rate = _num(self.rate, "rate", lo=0)
        self.lifetime = _range(self.lifetime, "lifetime", lo=1e-9)
        self.speed = _range(self.speed, "speed", lo=0)
        self.size = _range(self.size, "size", lo=0)
        self.spread_degrees = _num(self.spread_degrees, "spread_degrees", 0, 180)
        self.drag = _num(self.drag, "drag", lo=0)
        self.bounce = _num(self.bounce, "bounce", 0, 1)
        self.friction = _num(self.friction, "friction", 0, 1)
        self.particle_radius = _num(self.particle_radius, "particle_radius", lo=1e-9)
        self.particle_mass = _num(self.particle_mass, "particle_mass", lo=1e-9)
        self.max_particles = int(self.max_particles)
        if self.max_particles < 1:
            raise ValueError("max_particles must be >= 1")
        if self.ground_action not in ("kill", "bounce", "rest", "none"):
            raise ValueError("ground_action must be kill|bounce|rest|none")
        if self.ground_z is not None:
            self.ground_z = _num(self.ground_z, "ground_z")
        self._rng = random.Random(self.seed)

    @classmethod
    def rain(cls, center=(0, 0, 8), size=(20, 20), rate=400, seed=0, **kw):
        try:
            w, d = (float(v) for v in size)
        except (TypeError, ValueError):
            w = d = float(size)
        opts = dict(origin=center, rate=rate, lifetime=(1.2, 2.0),
                    speed=(9, 13), direction=(0, 0, -1), spread_degrees=2,
                    gravity=(0, 0, -2), size=(0.015, 0.03), color="#bcd6e8",
                    spawn_box=(w / 2, d / 2, 0.5), stretch=8.0,
                    ground_action="kill", seed=seed)
        opts.update(kw)
        return cls(**opts)

    @classmethod
    def sparks(cls, origin=(0, 0, 0.2), rate=160, seed=0, **kw):
        opts = dict(origin=origin, rate=rate, lifetime=(0.35, 1.1),
                    speed=(2.5, 6.5), direction=(0, 0, 1),
                    spread_degrees=55, gravity=(0, 0, -9.81), drag=0.7,
                    size=(0.015, 0.04), color="#ffb347",
                    ground_action="bounce", bounce=0.45, stretch=3.0,
                    seed=seed)
        opts.update(kw)
        return cls(**opts)

    @classmethod
    def snow(cls, center=(0, 0, 7), size=(20, 20), rate=120, seed=0, **kw):
        try:
            w, d = (float(v) for v in size)
        except (TypeError, ValueError):
            w = d = float(size)
        opts = dict(origin=center, rate=rate, lifetime=(7, 12),
                    speed=(0.5, 1.1), direction=(0, 0, -1),
                    spread_degrees=12, gravity=(0, 0, -0.25), drag=0.4,
                    size=(0.035, 0.09), color="#ffffff",
                    spawn_box=(w / 2, d / 2, 0.5), sway=0.35,
                    ground_action="rest", seed=seed)
        opts.update(kw)
        return cls(**opts)

    @classmethod
    def fountain(cls, origin=(0, 0, 0.2), rate=300, seed=0, **kw):
        opts = dict(origin=origin, rate=rate, lifetime=(1.2, 2.2),
                    speed=(4.5, 6.5), direction=(0, 0, 1),
                    spread_degrees=14, gravity=(0, 0, -9.81),
                    size=(0.03, 0.06), color="#7fd4ff",
                    ground_action="bounce", bounce=0.35, seed=seed)
        opts.update(kw)
        return cls(**opts)

    def _spawn_one(self):
        rng = self._rng
        spread = math.radians(self.spread_degrees)
        cos_t = 1 - rng.random() * (1 - math.cos(spread)) if spread else 1.0
        sin_t = math.sqrt(max(0.0, 1 - cos_t * cos_t))
        phi = rng.uniform(0, 2 * math.pi)
        u, v = _basis(self.direction)
        direction = _add(_mul(self.direction, cos_t),
                         _mul(_add(_mul(u, math.cos(phi)),
                                   _mul(v, math.sin(phi))), sin_t))
        pos = tuple(self.origin[i] + rng.uniform(-self.spawn_box[i],
                                                  self.spawn_box[i])
                    for i in range(3))
        self.particles.append(Particle(
            position=pos, velocity=_mul(direction, rng.uniform(*self.speed)),
            lifetime=rng.uniform(*self.lifetime),
            size=rng.uniform(*self.size), color=self.color,
            stretch=self.stretch, phase=rng.uniform(0, 2 * math.pi)))

    def burst(self, count):
        count = int(count)
        if count < 0:
            raise ValueError("count must be >= 0")
        for _ in range(min(count, self.max_particles - len(self.particles))):
            self._spawn_one()
        return self

    def prewarm(self, seconds, dt=1 / 30, world=None):
        steps = round(_num(seconds, "seconds", lo=0) / dt)
        for _ in range(steps):
            self.step(dt, world=world)
        self.time = 0.0
        return self

    def _collide_particle(self, p, world):
        """Push one particle out of statics + bodies; reflect velocity."""
        r = max(p.size, self.particle_radius) if self.collide_particles else p.size
        targets = []
        if world is not None:
            for c in world.colliders:
                if isinstance(c, Plane):
                    targets.append(("plane", c, None))
                elif isinstance(c, StaticBox):
                    targets.append(("box", c.center, c.half_extents, None))
                elif isinstance(c, StaticSphere):
                    targets.append(("sphere", c.center, c.radius, None))
            for b in world.bodies:
                if b.shape == "sphere":
                    targets.append(("sphere", b.position, b.radius, b))
                else:
                    targets.append(("box", b.position, b.half_extents, b))
        for target in targets:
            kind = target[0]
            body = target[-1]
            if kind == "plane":
                c = target[1]
                depth = c.offset + r - _dot(p.position, c.normal)
                if depth <= 0:
                    continue
                normal = c.normal
                p.position = _add(p.position, _mul(normal, depth))
            elif kind == "sphere":
                center, radius = target[1], target[2]
                delta = _sub(p.position, center)
                dist, reach = _len(delta), r + radius
                if dist >= reach:
                    continue
                normal = _mul(delta, 1 / dist) if dist > 1e-12 else (0.0, 0.0, 1.0)
                p.position = _add(p.position, _mul(normal, reach - dist))
            else:
                center, half = target[1], target[2]
                closest = tuple(_clamp(p.position[i], center[i] - half[i],
                                       center[i] + half[i]) for i in range(3))
                delta = _sub(p.position, closest)
                dist = _len(delta)
                if dist > 1e-12:
                    if dist >= r:
                        continue
                    normal = _mul(delta, 1 / dist)
                    p.position = _add(p.position, _mul(normal, r - dist))
                else:
                    gaps = [half[i] - abs(p.position[i] - center[i])
                            for i in range(3)]
                    axis = min(range(3), key=lambda i: gaps[i])
                    sign = 1.0 if p.position[axis] >= center[axis] else -1.0
                    normal = tuple(sign if i == axis else 0.0 for i in range(3))
                    p.position = _add(p.position, _mul(normal, gaps[axis] + r))
            base_v = body.velocity if body is not None else (0.0, 0.0, 0.0)
            rel_v = _sub(p.velocity, base_v)
            vn = _dot(rel_v, normal)
            if vn < 0:
                self.collisions += 1
                v = _sub(rel_v, _mul(normal, (1 + self.bounce) * vn))
                tangent = _sub(v, _mul(normal, _dot(v, normal)))
                v = _sub(v, _mul(tangent, self.friction))
                p.velocity = _add(base_v, v)
                if self.two_way and body is not None and not body.sleeping:
                    impulse = _mul(normal, vn * self.particle_mass)
                    body.velocity = _add(body.velocity,
                                         _mul(impulse, 1.0 / body.mass))

    def _collide_each_other(self):
        r = self.particle_radius
        cell = 2 * r
        grid = {}
        for idx, p in enumerate(self.particles):
            key = tuple(int(p.position[i] // cell) for i in range(3))
            grid.setdefault(key, []).append(idx)
        for idx, p in enumerate(self.particles):
            key = tuple(int(p.position[i] // cell) for i in range(3))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for jdx in grid.get((key[0] + dx, key[1] + dy,
                                             key[2] + dz), ()):
                            if jdx <= idx:
                                continue
                            q = self.particles[jdx]
                            delta = _sub(p.position, q.position)
                            dist = _len(delta)
                            if dist >= 2 * r or dist < 1e-12:
                                continue
                            push = _mul(delta, (2 * r - dist) / (2 * dist))
                            p.position = _add(p.position, push)
                            q.position = _sub(q.position, push)
                            self.collisions += 1

    def step(self, dt, world=None, substeps=1):
        dt = _num(dt, "dt", lo=1e-9)
        for _ in range(max(1, int(substeps))):
            self._step(dt / max(1, int(substeps)), world)
        return self

    def _step(self, dt, world):
        self.time += dt
        self._carry += self.rate * dt
        emit = int(self._carry)
        self._carry -= emit
        for _ in range(min(emit, self.max_particles - len(self.particles))):
            self._spawn_one()
        kept = []
        for p in self.particles:
            p.age += dt
            if not p.alive:
                continue
            p.velocity = _add(p.velocity, _mul(self.gravity, dt))
            if self.drag:
                p.velocity = _mul(p.velocity, math.exp(-self.drag * dt))
            move = _add(p.velocity, self.wind)
            if self.sway:
                move = _add(move, (math.sin(p.age * self.sway_frequency
                                            + p.phase) * self.sway,
                                   math.cos(p.age * self.sway_frequency * 0.83
                                            + p.phase) * self.sway * 0.6, 0.0))
            p.position = _add(p.position, _mul(move, dt))
            if world is not None:
                self._collide_particle(p, world)
            elif (self.ground_z is not None and self.ground_action != "none"
                    and p.position[2] <= self.ground_z and p.velocity[2] < 0):
                if self.ground_action == "kill":
                    continue
                p.position = (p.position[0], p.position[1], self.ground_z)
                self.collisions += 1
                if self.ground_action == "bounce":
                    p.velocity = (p.velocity[0] * (1 - self.friction),
                                  p.velocity[1] * (1 - self.friction),
                                  -p.velocity[2] * self.bounce)
                else:
                    p.velocity = (0.0, 0.0, 0.0)
            kept.append(p)
        self.particles = kept
        if self.collide_particles and len(self.particles) > 1:
            self._collide_each_other()

    def positions(self):
        return [p.position for p in self.particles]

    def snapshot(self):
        return [{"position": p.position, "velocity": p.velocity,
                 "size": p.size, "color": p.color, "alpha": p.alpha,
                 "stretch": p.stretch} for p in self.particles]

    def bake(self, duration=2.0, fps=24, world=None):
        duration = _num(duration, "duration", lo=0)
        fps = _num(fps, "fps", lo=1e-9)
        frames = [{"time": self.time, "particles": self.snapshot()}]
        for _ in range(round(duration * fps)):
            self.step(1.0 / fps, world=world)
            frames.append({"time": self.time, "particles": self.snapshot()})
        return frames

    def __len__(self):
        return len(self.particles)


def cheat_sheet():
    return (
        "wave19 A11 physics cheat sheet (Z-up, metres, seconds)\n"
        "  world = World()  # CCD + island sleeping on; World(ccd=False) off\n"
        "  world.ball(pos, radius=, velocity=, ccd=None|True|False)\n"
        "  world.box(pos, size=(x,y,z), friction=, bounciness=, mass=)\n"
        "  world.add_static_box(center, size=, name=) / add_static_sphere /\n"
        "        add_plane(normal=, offset=)\n"
        "  hinge/slider/spring/point/fixed/rope/distance/piston/generic/\n"
        "        generic_spring/motor(world, a, b|pivot=/anchor=, ...,\n"
        "        break_force=N)  # joint.broken / break_load / load\n"
        "  world.step(dt, substeps=) -> [Collision(..., ccd=True/False)]\n"
        "  world.bake(duration=, fps=) -> frames with sleeping flags\n"
        "  ParticleSystem.fountain/sparks/rain/snow(...); .step(dt, world=)\n"
        "        particles collide with statics + bodies;\n"
        "        collide_particles=True adds particle-particle repulsion;\n"
        "        two_way=True lets particles push bodies\n"
        "  limits: sphere/AABB shapes, rotation visual, no torque tensor"
    )
