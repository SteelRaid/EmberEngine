"""Easy rigid-body joints for Ashen: hinge, slider, spring, point,
fixed, distance/rope, piston, generic, generic-spring, motor, breakable
(the full Blender rigid-body constraint set).

For an AI (or human) directing a shot, not a Blender replacement::

    from physics import World
    from joints import hinge, slider, spring

    world = World()
    door = world.box((1, 0, 1), size=(2, 0.1, 2), name="door")
    hinge(world, door, pivot=(0, 0, 1), axis=(0, 0, 1),
          limits=(0, 110), motor_speed=45)      # motorised door, degrees
    cart = world.box((0, 3, 0.5), name="cart")
    slider(world, cart, axis=(1, 0, 0), limits=(-1, 2), motor_speed=0.5)
    ball = world.ball((0, -3, 3))
    spring(world, ball, anchor=(0, -3, 5), stiffness=60, damping=1.5,
           break_force=80)                       # snaps under >80 N
    world.bake(duration=2, fps=24)               # joints solve inside step()

Two-body form: pass a second body instead of ``pivot=``/``anchor=``
(``hinge(world, a, b, axis=...)``); the joint then constrains the
relative motion of the two centres.  ``motor_speed`` is degrees/second
for a hinge, metres/second for a slider; ``motor_strength`` caps how
fast the motor may change velocity (m/s^2, ``None`` = instant).
``break_force`` (newtons) applies to every joint kind: once the load
exceeds it the joint sets ``broken=True``, records ``break_load`` and
stops constraining -- check ``joint.broken`` for the snap moment.

Deterministic, stdlib only.  Worlds with joints run the pure-Python
solver (the optional Rust core has no joints yet); joint-free worlds
keep the Rust fast path unchanged.

Honest limits: bodies in physics.py are point masses (sphere/AABB
collision, rotation is visual), so joints constrain body *centres* --
there is no torque/inertia tensor, no off-centre anchor leverage, and
a hinge does not swing a box's collision shape around.  The hinge
motor still writes ``angular_velocity`` so the rendered body turns.
Break loads for positional joints (hinge/slider) are estimated from
the correction impulse per substep, F ~= correction/(inv_mass*dt^2),
which reads ~m*g for a body hanging on the joint; springs report
their true Hooke force.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = ["JointError", "HingeJoint", "SliderJoint", "SpringJoint",
           "PointJoint", "FixedJoint", "DistanceJoint", "PistonJoint",
           "GenericJoint", "GenericSpringJoint", "MotorJoint",
           "hinge", "slider", "spring", "point", "fixed", "distance",
           "rope", "piston", "generic", "generic_spring", "motor",
           "JOINT_KINDS", "make_joint", "step_joint", "ragdoll",
           "joint_summary", "cheat_sheet"]


class JointError(ValueError):
    """A mistake with the fix written into the message."""


def _vec(value, name="vector"):
    try:
        x, y, z = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise JointError(f"{name} must be three numbers, got {value!r}") from exc
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise JointError(f"{name} must be finite, got {value!r}")
    return (x, y, z)


def _num(value, name, lo=None):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise JointError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(value):
        raise JointError(f"{name} must be finite, got {value!r}")
    if lo is not None and value < lo:
        raise JointError(f"{name} must be >= {lo}, got {value}")
    return value


def _add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])
def _len(a): return math.sqrt(_dot(a, a))


def _unit(a, name="axis"):
    a = _vec(a, name)
    n = _len(a)
    if n < 1e-12:
        raise JointError(f"{name} must have nonzero length, got {a!r}")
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
        raise JointError(f"{name} must be (low, high) or None, "
                         f"got {value!r}") from exc
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
        raise JointError(f"{name} must be finite with low <= high, "
                         f"got {value!r}")
    return (lo, hi)


@dataclass
class _Joint:
    a: object                       # RigidBody
    b: object = None                # RigidBody, or None = world anchor
    anchor: tuple = None            # world point when b is None
    break_force: float = None       # newtons; None = unbreakable
    name: str = "joint"
    enabled: bool = True            # Blender Enabled toggle
    disable_collision: bool = False  # bodies don't collide with each other
    override_iterations: int = 0    # 0 = world solver iterations
    broken: bool = field(default=False, init=False)
    break_load: float = field(default=0.0, init=False)   # load that snapped it
    load: float = field(default=0.0, init=False)         # last load, N

    def __post_init__(self):
        if self.b is not None and self.b is self.a:
            raise JointError("a joint needs two different bodies "
                             "(or one body + anchor=/pivot=)")
        if self.b is None:
            if self.anchor is None:
                raise JointError("pass a second body, or anchor=/pivot= "
                                 "for a world-fixed joint")
            self.anchor = _vec(self.anchor, "anchor")
        elif self.anchor is not None:
            raise JointError("pass either a second body or anchor=/pivot=, "
                             "not both")
        if self.break_force is not None:
            self.break_force = _num(self.break_force, "break_force", lo=1e-9)
        if int(self.override_iterations) != self.override_iterations \
                or self.override_iterations < 0:
            raise JointError("override_iterations must be an int >= 0")
        self.override_iterations = int(self.override_iterations)
        self._init_geometry()

    # -- geometry hooks ---------------------------------------------------
    def _init_geometry(self):
        pass

    def _rel(self):
        """Vector from the joint origin (anchor / body b) to body a."""
        origin = self.anchor if self.b is None else self.b.position
        return _sub(self.a.position, origin)

    def _inv_sum(self):
        return self.a.inverse_mass + (self.b.inverse_mass if self.b else 0.0)

    def _move(self, delta):
        """Move a by +delta (split with b by inverse mass)."""
        inv = self._inv_sum()
        self.a.position = _add(self.a.position,
                               _mul(delta, self.a.inverse_mass / inv))
        if self.b is not None:
            self.b.position = _sub(self.b.position,
                                   _mul(delta, self.b.inverse_mass / inv))

    def _check_break(self, load):
        # Positional joints solve in several passes per substep; the
        # first pass carries the load, later passes ~0.  World resets
        # load each substep, so keep the max seen within it.
        self.load = max(self.load, load)
        if (not self.broken and self.break_force is not None
                and load > self.break_force):
            self.broken = True
            self.break_load = load
        return self.broken

    def _project(self, delta, dt, kill_dirs=()):
        """Positional projection with break check + velocity cleanup.

        Returns False if the joint snapped under this correction.
        ``kill_dirs``: unit directions whose relative-velocity component
        the constraint forbids (removed, split by inverse mass)."""
        correction = _len(delta)
        if correction == 0.0:
            return True
        if self._check_break(correction / (self._inv_sum() * dt * dt)):
            return False
        self._wake()
        self._move(delta)
        share_a = self.a.inverse_mass / self._inv_sum()
        for direction in kill_dirs:
            rel_v = _sub(self.a.velocity,
                         self.b.velocity if self.b else (0.0, 0.0, 0.0))
            vn = _dot(rel_v, direction)
            self.a.velocity = _sub(self.a.velocity,
                                   _mul(direction, vn * share_a))
            if self.b is not None:
                self.b.velocity = _add(self.b.velocity,
                                       _mul(direction, vn * (1.0 - share_a)))
        return True

    def _wake(self):
        self.a.sleeping = False
        if self.b is not None:
            self.b.sleeping = False

    # -- solver hooks (called by physics.World._step) ---------------------
    def apply_forces(self, dt):
        """Velocity-level terms (spring force, motors), before integrate."""

    def solve(self, dt):
        """Positional projection, after integrate + collisions."""


class HingeJoint(_Joint):
    """Rotate about ``axis`` through the pivot / body b.  ``limits`` are
    degrees relative to the starting angle; ``motor_speed`` deg/s."""

    def __init__(self, a, b=None, pivot=None, axis=(0, 0, 1), limits=None,
                 motor_speed=0.0, motor_strength=None, **kw):
        self.axis = _unit(axis)
        self.limits = _limits(limits)
        self.motor_speed = _num(motor_speed, "motor_speed")
        self.motor_strength = (None if motor_strength is None else
                               _num(motor_strength, "motor_strength", lo=0))
        super().__init__(a, b, anchor=pivot, **kw)

    def _init_geometry(self):
        rel = self._rel()
        self._axial = _dot(rel, self.axis)
        radial = _sub(rel, _mul(self.axis, self._axial))
        self._radius = _len(radial)
        if self._radius < 1e-9:
            raise JointError("hinge body centre lies on the hinge axis; "
                             "offset the body or move the pivot")
        self._u, self._v = _basis(self.axis)
        self._angle0 = self._angle(rel)

    def _angle(self, rel):
        return math.degrees(math.atan2(_dot(rel, self._v),
                                       _dot(rel, self._u)))

    @property
    def angle(self):
        """Current hinge angle, degrees relative to the start pose."""
        delta = self._angle(self._rel()) - self._angle0
        return (delta + 180.0) % 360.0 - 180.0

    def apply_forces(self, dt):
        if self.broken or not self.motor_speed:
            return
        self._wake()
        rel = self._rel()
        omega = _mul(self.axis, math.radians(self.motor_speed))
        desired = _cross(omega, rel)          # tangential velocity of a
        if self.b is not None:                # share it by inverse mass
            desired = _mul(desired, self.a.inverse_mass / self._inv_sum())
        tangent = _unit(_cross(self.axis, rel), "tangent")
        current = _dot(self.a.velocity, tangent)
        want = _dot(desired, tangent)
        change = want - current
        if self.motor_strength is not None:
            cap = self.motor_strength * dt
            change = max(-cap, min(cap, change))
        self.a.velocity = _add(self.a.velocity, _mul(tangent, change))
        if self.b is not None:
            share = change * self.b.mass / self.a.mass
            self.b.velocity = _sub(self.b.velocity, _mul(tangent, share))
        self.a.angular_velocity = _mul(self.axis, self.motor_speed)

    def solve(self, dt):
        if self.broken:
            return
        rel = self._rel()
        axial = _dot(rel, self.axis)
        radial = _sub(rel, _mul(self.axis, axial))
        radius = _len(radial)
        if radius < 1e-12:
            return
        target_angle = self._angle(rel)
        if self.limits is not None:
            delta = (target_angle - self._angle0 + 180.0) % 360.0 - 180.0
            clamped = max(self.limits[0], min(self.limits[1], delta))
            target_angle = self._angle0 + clamped
        theta = math.radians(target_angle)
        want = _add(_mul(self.axis, self._axial),
                    _mul(_add(_mul(self._u, math.cos(theta)),
                              _mul(self._v, math.sin(theta))), self._radius))
        delta = _sub(want, rel)
        correction = _len(delta)
        if self._check_break(correction / (self._inv_sum() * dt * dt)):
            return          # snapped: no projection, body keeps velocity
        if correction > 0:
            self._wake()
            self._move(delta)
            # Keep velocity consistent with the projection (no energy gain
            # from the constraint): remove the radial/axial components the
            # hinge forbids, relative to b.
            rel_v = _sub(self.a.velocity,
                         self.b.velocity if self.b else (0.0, 0.0, 0.0))
            radial_dir = _mul(radial, 1.0 / radius)
            for direction in (self.axis, radial_dir):
                vn = _dot(rel_v, direction)
                share_a = self.a.inverse_mass / self._inv_sum()
                self.a.velocity = _sub(self.a.velocity,
                                       _mul(direction, vn * share_a))
                if self.b is not None:
                    self.b.velocity = _add(
                        self.b.velocity,
                        _mul(direction, vn * (1.0 - share_a)))
        load = correction / (self._inv_sum() * dt * dt)
        self._check_break(load)


class SliderJoint(_Joint):
    """Slide along ``axis`` (prismatic).  ``limits`` are metres of travel
    relative to the start; ``motor_speed`` is m/s along the axis."""

    def __init__(self, a, b=None, anchor=None, axis=(1, 0, 0), limits=None,
                 motor_speed=0.0, motor_strength=None, **kw):
        self.axis = _unit(axis)
        self.limits = _limits(limits)
        self.motor_speed = _num(motor_speed, "motor_speed")
        self.motor_strength = (None if motor_strength is None else
                               _num(motor_strength, "motor_strength", lo=0))
        if b is None and anchor is None:
            anchor = a.position   # slide line through the start pose
        super().__init__(a, b, anchor=anchor, **kw)

    def _init_geometry(self):
        rel = self._rel()
        self._along0 = _dot(rel, self.axis)
        self._perp = _sub(rel, _mul(self.axis, self._along0))

    @property
    def travel(self):
        """Metres slid along the axis from the start pose."""
        return _dot(self._rel(), self.axis) - self._along0

    def apply_forces(self, dt):
        if self.broken or not self.motor_speed:
            return
        self._wake()
        rel_v = _sub(self.a.velocity,
                     self.b.velocity if self.b else (0.0, 0.0, 0.0))
        change = self.motor_speed - _dot(rel_v, self.axis)
        if self.motor_strength is not None:
            cap = self.motor_strength * dt
            change = max(-cap, min(cap, change))
        share_a = self.a.inverse_mass / self._inv_sum()
        self.a.velocity = _add(self.a.velocity,
                               _mul(self.axis, change * share_a))
        if self.b is not None:
            self.b.velocity = _sub(self.b.velocity,
                                   _mul(self.axis, change * (1.0 - share_a)))

    def solve(self, dt):
        if self.broken:
            return
        rel = self._rel()
        along = _dot(rel, self.axis)
        if self.limits is not None:
            travel = max(self.limits[0],
                         min(self.limits[1], along - self._along0))
            along = self._along0 + travel
        want = _add(self._perp, _mul(self.axis, along))
        delta = _sub(want, rel)
        correction = _len(delta)
        if self._check_break(correction / (self._inv_sum() * dt * dt)):
            return          # snapped: no projection, body keeps velocity
        if correction > 0:
            self._wake()
            self._move(delta)
            rel_v = _sub(self.a.velocity,
                         self.b.velocity if self.b else (0.0, 0.0, 0.0))
            perp_v = _sub(rel_v, _mul(self.axis, _dot(rel_v, self.axis)))
            share_a = self.a.inverse_mass / self._inv_sum()
            self.a.velocity = _sub(self.a.velocity, _mul(perp_v, share_a))
            if self.b is not None:
                self.b.velocity = _add(self.b.velocity,
                                       _mul(perp_v, 1.0 - share_a))
            if self.limits is not None and (
                    (self.travel <= self.limits[0] + 1e-9
                     and _dot(rel_v, self.axis) < 0)
                    or (self.travel >= self.limits[1] - 1e-9
                        and _dot(rel_v, self.axis) > 0)):
                vn = _dot(rel_v, self.axis)
                self.a.velocity = _sub(self.a.velocity,
                                       _mul(self.axis, vn * share_a))
                if self.b is not None:
                    self.b.velocity = _add(
                        self.b.velocity,
                        _mul(self.axis, vn * (1.0 - share_a)))


class SpringJoint(_Joint):
    """Hooke spring between two centres (or a centre and an anchor):
    F = -stiffness*(length-rest_length) - damping*closing speed."""

    def __init__(self, a, b=None, anchor=None, rest_length=None,
                 stiffness=50.0, damping=0.0, **kw):
        self.stiffness = _num(stiffness, "stiffness", lo=0)
        self.damping = _num(damping, "damping", lo=0)
        self.rest_length = (None if rest_length is None else
                            _num(rest_length, "rest_length", lo=0))
        super().__init__(a, b, anchor=anchor, **kw)

    def _init_geometry(self):
        if self.rest_length is None:
            self.rest_length = _len(self._rel())

    @property
    def length(self):
        return _len(self._rel())

    @property
    def stretch(self):
        return self.length - self.rest_length

    def force(self):
        """Current spring force magnitude, newtons (signed: + stretched)."""
        rel = self._rel()
        length = _len(rel)
        if length < 1e-12:
            return 0.0
        direction = _mul(rel, 1.0 / length)
        rel_v = _sub(self.a.velocity,
                     self.b.velocity if self.b else (0.0, 0.0, 0.0))
        return (self.stiffness * (length - self.rest_length)
                + self.damping * _dot(rel_v, direction))

    def apply_forces(self, dt):
        if self.broken:
            return
        rel = self._rel()
        length = _len(rel)
        if length < 1e-12:
            return
        load = self.force()
        if self._check_break(abs(load)):
            return
        if load == 0.0:
            return
        self._wake()
        impulse = _mul(rel, -load * dt / length)   # pulls a toward origin
        self.a.velocity = _add(self.a.velocity,
                               _mul(impulse, self.a.inverse_mass))
        if self.b is not None:
            self.b.velocity = _sub(self.b.velocity,
                                   _mul(impulse, self.b.inverse_mass))


class PointJoint(_Joint):
    """Ball-and-socket (Blender "Point"): centre stays ``length`` from
    the pivot / body b, free to swing in any direction.  ``cone_deg``
    optionally limits swing to a cone around ``cone_axis`` (default:
    the starting direction) -- a shoulder / joystick joint."""

    def __init__(self, a, b=None, pivot=None, length=None, cone_deg=None,
                 cone_axis=None, **kw):
        self.length = (None if length is None
                       else _num(length, "length", lo=1e-9))
        self.cone_deg = (None if cone_deg is None
                         else _num(cone_deg, "cone_deg", lo=0))
        if self.cone_deg is not None and self.cone_deg > 180:
            raise JointError("cone_deg must be <= 180")
        self.cone_axis = (None if cone_axis is None else _unit(cone_axis,
                                                               "cone_axis"))
        super().__init__(a, b, anchor=pivot, **kw)

    def _init_geometry(self):
        rel = self._rel()
        if self.length is None:
            self.length = _len(rel)
            if self.length < 1e-9:
                raise JointError("point joint length is zero; offset the "
                                 "body or pass length=")
        if self.cone_axis is None and _len(rel) > 1e-12:
            self.cone_axis = _mul(rel, 1.0 / _len(rel))

    @property
    def swing_deg(self):
        rel = self._rel()
        if _len(rel) < 1e-12 or self.cone_axis is None:
            return 0.0
        cosang = max(-1.0, min(1.0, _dot(rel, self.cone_axis) / _len(rel)))
        return math.degrees(math.acos(cosang))

    def solve(self, dt):
        if self.broken:
            return
        rel = self._rel()
        dist = _len(rel)
        if dist < 1e-12:
            rel, dist = _mul(self.cone_axis or (0, 0, -1), 1e-9), 1e-9
        direction = _mul(rel, 1.0 / dist)
        if self.cone_deg is not None and self.swing_deg > self.cone_deg:
            # Rotate direction back onto the cone surface.
            perp = _sub(direction, _mul(self.cone_axis,
                                        _dot(direction, self.cone_axis)))
            if _len(perp) > 1e-12:
                theta = math.radians(self.cone_deg)
                direction = _add(_mul(self.cone_axis, math.cos(theta)),
                                 _mul(_unit(perp), math.sin(theta)))
        want = _mul(direction, self.length)
        self._project(_sub(want, rel), dt, kill_dirs=(direction,))


class FixedJoint(_Joint):
    """Weld (Blender "Fixed"): relative centre offset never changes;
    rotation offset and angular velocity are kept in sync too."""

    def __init__(self, a, b=None, anchor=None, **kw):
        if b is None and anchor is None:
            anchor = a.position
        super().__init__(a, b, anchor=anchor, **kw)

    def _init_geometry(self):
        self._rel0 = self._rel()
        base = self.b.rotation if self.b else (0.0, 0.0, 0.0)
        self._rot0 = tuple(self.a.rotation[i] - base[i] for i in range(3))

    def solve(self, dt):
        if self.broken:
            return
        delta = _sub(self._rel0, self._rel())
        dirs = [(1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0)]
        if self._project(delta, dt, kill_dirs=dirs):
            base = self.b.rotation if self.b else (0.0, 0.0, 0.0)
            self.a.rotation = tuple((base[i] + self._rot0[i]) % 360.0
                                    for i in range(3))
            if self.b is not None:
                self.a.angular_velocity = self.b.angular_velocity


class DistanceJoint(_Joint):
    """Rope / strut: only inequality limits on centre distance.
    ``max_length`` = rope (slack inside, taut at the limit);
    ``min_length`` = spreader bar.  Either or both."""

    def __init__(self, a, b=None, anchor=None, min_length=None,
                 max_length=None, **kw):
        self.min_length = (None if min_length is None
                           else _num(min_length, "min_length", lo=0))
        self.max_length = (None if max_length is None
                           else _num(max_length, "max_length", lo=1e-9))
        if self.min_length is None and self.max_length is None:
            raise JointError("distance joint needs min_length and/or "
                             "max_length (use point() for a fixed length)")
        if (self.min_length is not None and self.max_length is not None
                and self.min_length > self.max_length):
            raise JointError("min_length must be <= max_length")
        super().__init__(a, b, anchor=anchor, **kw)

    @property
    def length(self):
        return _len(self._rel())

    @property
    def taut(self):
        return (self.max_length is not None
                and self.length >= self.max_length - 1e-9)

    def solve(self, dt):
        if self.broken:
            return
        rel = self._rel()
        dist = _len(rel)
        if dist < 1e-12:
            return
        target = None
        if self.max_length is not None and dist > self.max_length:
            target = self.max_length
        elif self.min_length is not None and dist < self.min_length:
            target = self.min_length
        if target is None:
            return                      # slack: no force at all
        direction = _mul(rel, 1.0 / dist)
        self._project(_mul(direction, target - dist), dt,
                      kill_dirs=(direction,))


class PistonJoint(SliderJoint):
    """Blender "Piston": slides along ``axis`` AND spins about it.
    ``motor_speed`` = linear m/s, ``spin_speed`` = deg/s about the axis,
    ``spin_limits`` = degrees of total twist from the start."""

    def __init__(self, a, b=None, anchor=None, axis=(1, 0, 0), limits=None,
                 motor_speed=0.0, motor_strength=None, spin_speed=0.0,
                 spin_limits=None, **kw):
        self.spin_speed = _num(spin_speed, "spin_speed")
        self.spin_limits = _limits(spin_limits, "spin_limits")
        self.angle = 0.0                # accumulated twist, degrees
        super().__init__(a, b, anchor=anchor, axis=axis, limits=limits,
                         motor_speed=motor_speed,
                         motor_strength=motor_strength, **kw)

    def apply_forces(self, dt):
        if self.broken:
            return
        super().apply_forces(dt)
        if not self.spin_speed:
            return
        self._wake()
        self.angle += self.spin_speed * dt
        if self.spin_limits is not None:
            clamped = max(self.spin_limits[0],
                          min(self.spin_limits[1], self.angle))
            hit = clamped != self.angle
            self.angle = clamped
        else:
            hit = False
        self.a.angular_velocity = _mul(self.axis,
                                       0.0 if hit else self.spin_speed)


def _axis_limits(value, name):
    """(x, y, z) each None or (lo, hi); None overall = unconstrained."""
    if value is None:
        return (None, None, None)
    try:
        items = list(value)
    except TypeError as exc:
        raise JointError(f"{name} must be (x, y, z) of (lo, hi)/None") from exc
    if len(items) != 3:
        raise JointError(f"{name} must have 3 entries (x, y, z), "
                         f"got {value!r}")
    return tuple(_limits(v, f"{name}[{i}]") for i, v in enumerate(items))


def _axis_nums(value, name, lo=None):
    if isinstance(value, (int, float)):
        value = (value, value, value)
    try:
        items = list(value)
    except TypeError as exc:
        raise JointError(f"{name} must be a number or (x, y, z)") from exc
    if len(items) != 3:
        raise JointError(f"{name} must have 3 entries (x, y, z)")
    return tuple(_num(v, f"{name}[{i}]", lo=lo) for i, v in enumerate(items))


class GenericJoint(_Joint):
    """Blender "Generic": independent per-axis linear limits (metres of
    relative offset from the start pose) and angular limits (degrees of
    body a's rotation from its start).  None on an axis = free."""

    def __init__(self, a, b=None, anchor=None, linear_limits=None,
                 angular_limits=None, **kw):
        self.linear_limits = _axis_limits(linear_limits, "linear_limits")
        self.angular_limits = _axis_limits(angular_limits, "angular_limits")
        if b is None and anchor is None:
            anchor = a.position
        super().__init__(a, b, anchor=anchor, **kw)

    def _init_geometry(self):
        self._rel0 = self._rel()
        self._rot0 = self.a.rotation

    def offset(self):
        """Current relative offset from the start pose, per axis."""
        return _sub(self._rel(), self._rel0)

    def solve(self, dt):
        if self.broken:
            return
        off = self.offset()
        want = list(off)
        kill = []
        for i in range(3):
            lim = self.linear_limits[i]
            if lim is not None:
                clamped = max(lim[0], min(lim[1], off[i]))
                if clamped != off[i]:
                    want[i] = clamped
                    axis = tuple(1.0 if j == i else 0.0 for j in range(3))
                    kill.append(axis)
        delta = tuple(want[i] - off[i] for i in range(3))
        if not self._project(delta, dt, kill_dirs=kill):
            return
        rot = list(self.a.rotation)
        for i in range(3):
            lim = self.angular_limits[i]
            if lim is not None:
                rel_rot = (rot[i] - self._rot0[i] + 180.0) % 360.0 - 180.0
                clamped = max(lim[0], min(lim[1], rel_rot))
                rot[i] = (self._rot0[i] + clamped) % 360.0
        self.a.rotation = tuple(rot)


class GenericSpringJoint(_Joint):
    """Blender "Generic Spring": per-axis Hooke spring + damper pulling
    the relative offset back to the start pose.  ``stiffness`` /
    ``damping`` are N/m (N*s/m), a scalar or (x, y, z); 0 = free axis."""

    def __init__(self, a, b=None, anchor=None, stiffness=50.0,
                 damping=0.0, **kw):
        self.stiffness = _axis_nums(stiffness, "stiffness", lo=0)
        self.damping = _axis_nums(damping, "damping", lo=0)
        if b is None and anchor is None:
            anchor = a.position
        super().__init__(a, b, anchor=anchor, **kw)

    def _init_geometry(self):
        self._rel0 = self._rel()

    def offset(self):
        return _sub(self._rel(), self._rel0)

    def force_vector(self):
        """Spring force on body a, newtons (vector)."""
        off = self.offset()
        rel_v = _sub(self.a.velocity,
                     self.b.velocity if self.b else (0.0, 0.0, 0.0))
        return tuple(-self.stiffness[i] * off[i]
                     - self.damping[i] * rel_v[i] for i in range(3))

    def apply_forces(self, dt):
        if self.broken:
            return
        force = self.force_vector()
        if self._check_break(_len(force)):
            return
        if force == (0.0, 0.0, 0.0):
            return
        self._wake()
        impulse = _mul(force, dt)
        self.a.velocity = _add(self.a.velocity,
                               _mul(impulse, self.a.inverse_mass))
        if self.b is not None:
            self.b.velocity = _sub(self.b.velocity,
                                   _mul(impulse, self.b.inverse_mass))


class MotorJoint(_Joint):
    """Blender "Motor": drive velocity, constrain nothing else.
    mode="linear": relative velocity along ``axis`` -> ``speed`` m/s.
    mode="angular": body a spins about ``axis`` at ``speed`` deg/s
    (visual rotation; centres are point masses).  ``strength`` caps
    acceleration (m/s^2 linear, deg/s^2 angular; None = instant)."""

    def __init__(self, a, b=None, anchor=None, axis=(0, 0, 1), speed=1.0,
                 mode="linear", strength=None, **kw):
        self.axis = _unit(axis)
        self.speed = _num(speed, "speed")
        if mode not in ("linear", "angular"):
            raise JointError("mode must be 'linear' or 'angular'")
        self.mode = mode
        self.strength = (None if strength is None
                         else _num(strength, "strength", lo=0))
        if b is None and anchor is None:
            anchor = a.position     # motor needs no anchor; keep base happy
        super().__init__(a, b, anchor=anchor, **kw)

    def apply_forces(self, dt):
        if self.broken:
            return
        self._wake()
        if self.mode == "angular":
            current = _dot(self.a.angular_velocity, self.axis)
            change = self.speed - current
            if self.strength is not None:
                cap = self.strength * dt
                change = max(-cap, min(cap, change))
            self.a.angular_velocity = _add(self.a.angular_velocity,
                                           _mul(self.axis, change))
            self.load = abs(change) / dt * self.a.mass
            return
        rel_v = _sub(self.a.velocity,
                     self.b.velocity if self.b else (0.0, 0.0, 0.0))
        change = self.speed - _dot(rel_v, self.axis)
        if self.strength is not None:
            cap = self.strength * dt
            change = max(-cap, min(cap, change))
        share_a = self.a.inverse_mass / self._inv_sum()
        self.a.velocity = _add(self.a.velocity,
                               _mul(self.axis, change * share_a))
        if self.b is not None:
            self.b.velocity = _sub(self.b.velocity,
                                   _mul(self.axis, change * (1.0 - share_a)))
        # Load estimate: force the motor had to exert this substep.
        self.load = abs(change) * share_a * self.a.mass / dt
        self._check_break(self.load)


# ---------------------------------------------------------------- factories
def _register(world, joint):
    add = getattr(world, "add_joint", None)
    if not callable(add):
        raise JointError("world must be a physics.World (needs add_joint)")
    return add(joint)


def hinge(world, a, b=None, **kw):
    """Create + register a HingeJoint.  See module docstring."""
    kw.setdefault("name", "hinge")
    return _register(world, HingeJoint(a, b, **kw))


def slider(world, a, b=None, **kw):
    """Create + register a SliderJoint."""
    kw.setdefault("name", "slider")
    return _register(world, SliderJoint(a, b, **kw))


def spring(world, a, b=None, **kw):
    """Create + register a SpringJoint."""
    kw.setdefault("name", "spring")
    return _register(world, SpringJoint(a, b, **kw))


def point(world, a, b=None, **kw):
    """Create + register a PointJoint (ball-and-socket)."""
    kw.setdefault("name", "point")
    return _register(world, PointJoint(a, b, **kw))


def fixed(world, a, b=None, **kw):
    """Create + register a FixedJoint (weld)."""
    kw.setdefault("name", "fixed")
    return _register(world, FixedJoint(a, b, **kw))


def distance(world, a, b=None, **kw):
    """Create + register a DistanceJoint (rope/strut limits)."""
    kw.setdefault("name", "distance")
    return _register(world, DistanceJoint(a, b, **kw))


def rope(world, a, b=None, length=None, **kw):
    """Rope: distance joint with only a max length (slack until taut)."""
    if length is None and "max_length" not in kw:
        raise JointError("rope needs length=")
    if length is not None:
        kw["max_length"] = length
    kw.setdefault("name", "rope")
    return _register(world, DistanceJoint(a, b, **kw))


def piston(world, a, b=None, **kw):
    """Create + register a PistonJoint (slide + spin about the axis)."""
    kw.setdefault("name", "piston")
    return _register(world, PistonJoint(a, b, **kw))


def generic(world, a, b=None, **kw):
    """Create + register a GenericJoint (per-axis limits)."""
    kw.setdefault("name", "generic")
    return _register(world, GenericJoint(a, b, **kw))


def generic_spring(world, a, b=None, **kw):
    """Create + register a GenericSpringJoint (per-axis springs)."""
    kw.setdefault("name", "generic_spring")
    return _register(world, GenericSpringJoint(a, b, **kw))


def motor(world, a, b=None, **kw):
    """Create + register a MotorJoint (velocity drive, no constraint)."""
    kw.setdefault("name", "motor")
    return _register(world, MotorJoint(a, b, **kw))


def cheat_sheet():
    return (
        "ashen_easy joints cheat sheet (Z-up, metres, seconds)\n"
        "  hinge(world, body, pivot=(x,y,z), axis=(0,0,1), limits=(lo,hi) deg,\n"
        "        motor_speed=deg/s, motor_strength=m/s^2, break_force=N)\n"
        "  slider(world, body, axis=(1,0,0), limits=(lo,hi) m, motor_speed=m/s)\n"
        "  spring(world, a, b|anchor=(x,y,z), stiffness=N/m, damping, rest_length)\n"
        "  point(world, body, pivot=, length=, cone_deg=) ball-and-socket\n"
        "  fixed(world, a, b) weld;  rope(world, a, b|anchor=, length=)\n"
        "  distance(world, a, b, min_length=, max_length=) rope/strut\n"
        "  piston(world, body, axis=, limits=, motor_speed=, spin_speed=deg/s)\n"
        "  generic(world, a, b, linear_limits=((lo,hi),None,None),\n"
        "          angular_limits=...) per-axis limits from start pose\n"
        "  generic_spring(world, a, b, stiffness=(kx,ky,kz), damping=)\n"
        "  motor(world, body, axis=, speed=, mode='linear'|'angular')\n"
        "  two-body: hinge/slider/spring(world, a, b, ...) constrains a vs b\n"
        "  joint.broken / joint.break_load / joint.load; hinge.angle deg;\n"
        "  slider.travel m; spring.length/stretch/force().  Joints solve\n"
        "  inside world.step()/bake(); worlds with joints use the Python\n"
        "  solver (Rust core has no joints yet)."
    )


# ================================================================ breadth
# Joint presets / reports (Blender rigid-body constraint workflows).

def spring_tuning(mass, period=1.0, damping_ratio=0.2):
    """(stiffness, damping) for a spring oscillating with ``period``
    seconds on ``mass`` kg: k = m(2pi/T)^2, c = 2 zeta sqrt(km)."""
    mass = _num(mass, "mass", lo=1e-9)
    period = _num(period, "period", lo=1e-9)
    damping_ratio = _num(damping_ratio, "damping_ratio", lo=0)
    stiffness = mass * (2 * math.pi / period) ** 2
    damping = 2 * damping_ratio * math.sqrt(stiffness * mass)
    return stiffness, damping


def pendulum(world, pivot=(0, 0, 4), length=2.0, angle_deg=35.0,
             radius=0.25, mass=2.0, name="pendulum"):
    """Preset: ball on a rope from ``pivot``, released at an angle.
    Returns (body, joint)."""
    pivot = _vec(pivot, "pivot")
    length = _num(length, "length", lo=1e-9)
    angle = math.radians(_num(angle_deg, "angle_deg"))
    start = (pivot[0] + length * math.sin(angle), pivot[1],
             pivot[2] - length * math.cos(angle))
    body = world.ball(start, radius=radius, mass=mass, name=name)
    joint = rope(world, body, anchor=pivot, length=length)
    return body, joint


def door(world, hinge_at=(0, 0, 1), width=1.0, height=2.0,
         open_deg=100.0, motor_speed=45.0, name="door"):
    """Preset: motorised hinged door panel. Returns (body, joint)."""
    hinge_at = _vec(hinge_at, "hinge_at")
    body = world.box((hinge_at[0] + width / 2, hinge_at[1], hinge_at[2]),
                     size=(width, 0.08, height), name=name)
    joint = hinge(world, body, pivot=hinge_at, axis=(0, 0, 1),
                  limits=(0, open_deg), motor_speed=motor_speed)
    return body, joint


def chain(world, start=(0, 0, 4), links=6, link_length=0.4,
          radius=0.09, mass=0.4, anchor=True):
    """Preset: hanging chain of balls joined by rope joints (first
    link anchored above ``start`` unless anchor=False).
    Returns (bodies, joints)."""
    start = _vec(start, "start")
    links = max(1, int(links))
    link_length = _num(link_length, "link_length", lo=1e-9)
    bodies, joints = [], []
    for i in range(links):
        body = world.ball(
            (start[0], start[1], start[2] - link_length * (i + 1)),
            radius=radius, mass=mass, name=f"chain{i}")
        bodies.append(body)
        if i == 0:
            if anchor:
                joints.append(rope(world, body, anchor=start,
                                   length=link_length))
        else:
            joints.append(rope(world, body, bodies[i - 1],
                               length=link_length))
    return bodies, joints


def joint_report(world):
    """[{name, kind, broken, load, break_force}] for every joint."""
    return [{"name": j.name, "kind": type(j).__name__,
             "broken": j.broken, "load": j.load,
             "break_force": j.break_force} for j in world.joints]


def broken_joints(world):
    """Joints that have snapped (break_force exceeded)."""
    return [j for j in world.joints if j.broken]


def repair_joints(world):
    """Un-break every joint (reset for next take); returns count."""
    count = 0
    for joint in world.joints:
        if joint.broken:
            joint.broken = False
            joint.break_load = 0.0
            joint.load = 0.0
            count += 1
    return count


def break_all_joints(world):
    """Force-break every joint (scripted collapse); returns count."""
    count = 0
    for joint in world.joints:
        if not joint.broken:
            joint.broken = True
            count += 1
    return count


def max_joint_load(world):
    """Highest current joint load in newtons (0 when no joints)."""
    return max((j.load for j in world.joints), default=0.0)


__all__ += ["spring_tuning", "pendulum", "door", "chain", "joint_report",
            "broken_joints", "repair_joints", "break_all_joints",
            "max_joint_load"]


# ================================================================ breadth 2
JOINT_KINDS = ("hinge", "slider", "spring", "point", "fixed", "distance",
               "rope", "piston", "generic", "generic_spring", "motor")

_FACTORIES = {}   # filled below, after factory functions exist


def make_joint(kind, world, a, b=None, **kw):
    """Create+register a joint by Blender kind name (data-driven rigs):
    make_joint('hinge', world, door, pivot=(0,0,1), limits=(0,110))."""
    kind = str(kind).strip().lower().replace("-", "_").replace(" ", "_")
    factory = _FACTORIES.get(kind)
    if factory is None:
        raise JointError(f"unknown joint kind {kind!r}; have "
                         f"{', '.join(JOINT_KINDS)}")
    return factory(world, a, b, **kw)


_FACTORIES.update({name: globals()[name] for name in JOINT_KINDS})


def step_joint(joint, dt):
    """Advance one joint manually (forces + solve), honouring the
    Blender Enabled toggle and broken state.  Returns True if it acted.
    Worlds normally call this inside step(); this is for custom loops."""
    if not joint.enabled or joint.broken:
        return False
    dt = _num(dt, "dt", lo=1e-9)
    joint.apply_forces(dt)
    joint.solve(dt)
    return True


def ragdoll(world, bodies, kind="point", cone_deg=45.0, **kw):
    """Ragdoll chain: connect consecutive bodies with ball-and-socket
    (point, cone-limited) joints -- or ``kind='hinge'`` with an axis in
    kw.  ``bodies`` is an ordered list (hips->spine->chest->head, or a
    limb).  Returns the joints.  Collision between linked bodies is
    disabled on each joint (Blender Disable Collisions)."""
    bodies = list(bodies)
    if len(bodies) < 2:
        raise JointError("ragdoll needs at least two bodies")
    joints = []
    for parent, child in zip(bodies, bodies[1:]):
        if kind == "point":
            joint = point(world, child, parent, cone_deg=cone_deg,
                          disable_collision=True, **kw)
        elif kind == "hinge":
            joint = hinge(world, child, parent,
                          disable_collision=True, **kw)
        else:
            raise JointError("ragdoll kind must be 'point' or 'hinge'")
        joints.append(joint)
    return joints


def joint_summary(world):
    """Counts by kind + broken/enabled totals for a world's joints."""
    by_kind = {}
    for joint in world.joints:
        kind = type(joint).__name__.replace("Joint", "").lower()
        by_kind[kind] = by_kind.get(kind, 0) + 1
    return {"total": len(world.joints), "by_kind": by_kind,
            "broken": sum(1 for j in world.joints if j.broken),
            "disabled": sum(1 for j in world.joints if not j.enabled),
            "max_load": max_joint_load(world)}
