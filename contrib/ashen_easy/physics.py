"""Easy deterministic physics, particles and scatter for Ashen (Z-up).

For an AI (or human) directing a shot, not a Blender replacement::

    from physics import World, Emitter, scatter, add_to_scene

    world = World()                       # gravity (0,0,-9.81), ground z=0
    ball = world.ball((0, 0, 3), radius=0.5, bounciness=0.7)
    frames = world.bake(duration=2, fps=24)   # [{time, bodies:{name:pos}}]

    rain = Emitter.rain(center=(0, 0, 8), size=(20, 20), seed=1).prewarm(1)
    rain.step(1 / 24); points = rain.positions()

    trees = scatter(80, size=(30, 20), seed=7, min_distance=1.5,
                    avoid=[(0, 0, 4)])    # keep a clearing at the origin
    add_to_scene(scene, tree_mesh, tree_mat, trees)

Deterministic: same seed + same dt sequence => identical results.
Stdlib only; when the optional Rust core is present (rust_accel.py,
ASHEN_RUST=0 disables it) World.step runs the same solver in Rust.  Honest limits: bodies are spheres or axis-aligned boxes
(rotation is visual/angular only, it does not change the collision shape);
fluids, or soft bodies in this module (rigid joints -- hinge/slider/
motor/spring/breakable -- live in joints.py and solve inside
World.step; cloth lives in cloth.py -- XPBD flag/curtain/drape),
continuous collision detection
(very fast bodies can tunnel through thin colliders -- use substeps),
or stacking solver beyond simple impulse + positional correction.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

__all__ = [
    "World", "RigidBody", "Collision", "Plane", "StaticBox", "StaticSphere",
    "StaticMesh",
    "Emitter", "Particle", "rain", "sparks", "snow",
    "combine_value", "bake_world_cached", "bake_emitter_cached",
    "Placement", "scatter", "grid", "ring", "add_to_scene",
]

Vec = tuple  # (x, y, z) floats, Z up, metres / seconds


def _rust():
    try:
        from . import rust_accel
    except ImportError:
        import rust_accel
    return rust_accel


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
    """Accept a number or (low, high); always return (low, high)."""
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
def _len(a): return math.sqrt(_dot(a, a))


def _unit(a, name="direction"):
    n = _len(a)
    if n < 1e-12:
        raise ValueError(f"{name} must have nonzero length")
    return _mul(a, 1.0 / n)


def _clamp(v, lo, hi): return lo if v < lo else hi if v > hi else v


COMBINE_MODES = ("average", "multiply", "maximum", "minimum")


def combine_value(a, b, mode="average"):
    """Combine two bodies' restitution/friction (Bullet combine modes)."""
    if mode == "average":
        return (a + b) / 2
    if mode == "multiply":
        return a * b
    if mode == "maximum":
        return max(a, b)
    if mode == "minimum":
        return min(a, b)
    raise ValueError(f"combine mode must be one of {COMBINE_MODES}, got {mode!r}")


# ---------------------------------------------------------------- colliders
@dataclass(frozen=True)
class Plane:
    """Infinite static plane. ``normal`` points out of the solid side."""
    normal: Vec = (0.0, 0.0, 1.0)
    offset: float = 0.0          # plane is {p : normal . p == offset}
    name: str = "plane"

    def __post_init__(self):
        object.__setattr__(self, "normal", _unit(_vec(self.normal, "normal")))
        object.__setattr__(self, "offset", _num(self.offset, "offset"))

    @classmethod
    def ground(cls, z=0.0):
        return cls((0, 0, 1), float(z), "ground")

    @classmethod
    def through(cls, point, normal, name="plane"):
        n = _unit(_vec(normal, "normal"))
        return cls(n, _dot(n, _vec(point, "point")), name)


@dataclass(frozen=True)
class StaticBox:
    """Axis-aligned static box (a step, wall block, crate you can't move)."""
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

    @property
    def minimum(self): return _sub(self.center, self.half_extents)
    @property
    def maximum(self): return _add(self.center, self.half_extents)


@dataclass(frozen=True)
class StaticSphere:
    center: Vec
    radius: float
    name: str = "sphere"

    def __post_init__(self):
        object.__setattr__(self, "center", _vec(self.center, "center"))
        object.__setattr__(self, "radius", _num(self.radius, "radius", lo=1e-9))


@dataclass(frozen=True)
class StaticMesh:
    """Static triangle-mesh collider (ramp, terrain, imported shape).

    ``vertices``: [(x,y,z), ...]; ``faces``: [(i,j,k), ...] indices.
    Bodies collide with the closest point on each triangle, so a ball
    rests/rolls on a ramp instead of an axis-aligned box. Sphere
    bodies are exact; box bodies use their extent along the contact
    normal (rotation is visual only, as everywhere in this module).
    """
    vertices: tuple
    faces: tuple
    name: str = "mesh"

    def __post_init__(self):
        verts = tuple(_vec(v, "vertex") for v in self.vertices)
        if len(verts) < 3:
            raise ValueError("StaticMesh needs at least 3 vertices")
        faces = []
        for f in self.faces:
            try:
                idx = tuple(int(i) for i in f)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"face must be three indices, got {f!r}") from exc
            if len(idx) != 3 or len(set(idx)) != 3:
                raise ValueError(f"face needs 3 distinct indices, got {f!r}")
            if any(i < 0 or i >= len(verts) for i in idx):
                raise ValueError(
                    f"face index out of range 0..{len(verts) - 1}: {f!r}")
            faces.append(idx)
        if not faces:
            raise ValueError("StaticMesh needs at least 1 face")
        object.__setattr__(self, "vertices", verts)
        object.__setattr__(self, "faces", tuple(faces))

    @classmethod
    def ramp(cls, width=4.0, depth=3.0, height=1.5, at=(0, 0, 0),
             name="ramp"):
        """A wedge: flat top edge at ``at.z+height``, sloping to ground."""
        w, d, h = width / 2, depth / 2, float(height)
        x, y, z = _vec(at, "at")
        v = [(x - w, y - d, z), (x + w, y - d, z), (x + w, y + d, z),
             (x - w, y + d, z), (x - w, y + d, z + h), (x + w, y + d, z + h)]
        f = [(0, 1, 5), (0, 5, 4),          # slope
             (3, 2, 5), (3, 5, 4),          # back
             (0, 4, 3), (1, 2, 5),          # sides
             (0, 3, 2), (0, 2, 1)]          # bottom
        return cls(tuple(v), tuple(f), name)


def _closest_on_triangle(p, a, b, c):
    """Closest point on triangle abc to p (Ericson, RTCD 5.1.5)."""
    ab, ac, ap = _sub(b, a), _sub(c, a), _sub(p, a)
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return a
    bp = _sub(p, b)
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return _add(a, _mul(ab, d1 / (d1 - d3)))
    cp = _sub(p, c)
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return _add(a, _mul(ac, d2 / (d2 - d6)))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return _add(b, _mul(_sub(c, b), w))
    denom = 1.0 / (va + vb + vc)
    return _add(a, _add(_mul(ab, vb * denom), _mul(ac, vc * denom)))


@dataclass(frozen=True)
class Collision:
    """One contact resolved during a step (for sound / squash / sparks)."""
    body: str
    other: str
    normal: Vec
    impact_speed: float          # closing speed before the bounce, m/s
    point: Vec


# ---------------------------------------------------------------- rigid body
@dataclass
class RigidBody:
    position: Vec
    velocity: Vec = (0.0, 0.0, 0.0)
    shape: str = "sphere"                    # "sphere" | "box"
    radius: float = 0.5                      # sphere
    half_extents: Vec = (0.5, 0.5, 0.5)      # box
    mass: float = 1.0
    bounciness: float = 0.5                  # restitution 0..1
    friction: float = 0.2                    # tangential loss on contact 0..1
    drag: float = 0.0                        # exponential air damping /s
    gravity_scale: float = 1.0
    collision_margin: float = 0.0  # extra contact skin, metres (Blender margin)
    restitution_combine: str = "average"   # average|multiply|maximum|minimum
    friction_combine: object = None        # None=legacy (no pair friction);
                                           # a mode enables pair friction
    angular_velocity: Vec = (0.0, 0.0, 0.0)  # degrees/s, visual rotation
    rotation: Vec = (0.0, 0.0, 0.0)          # degrees, for scene.add
    name: str = "body"
    sleeping: bool = field(default=False, init=False)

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
        self.collision_margin = _num(self.collision_margin,
                                     "collision_margin", lo=0)
        if self.restitution_combine not in COMBINE_MODES:
            raise ValueError(
                f"restitution_combine must be one of {COMBINE_MODES}")
        if (self.friction_combine is not None
                and self.friction_combine not in COMBINE_MODES):
            raise ValueError(
                f"friction_combine must be None or one of {COMBINE_MODES}")

    @property
    def speed(self): return _len(self.velocity)
    @property
    def inverse_mass(self): return 1.0 / self.mass

    @property
    def effective_radius(self):
        return self.radius + self.collision_margin

    @property
    def effective_half_extents(self):
        m = self.collision_margin
        return tuple(h + m for h in self.half_extents)

    def extent_along(self, normal):
        if self.shape == "sphere":
            return self.effective_radius
        return sum(abs(normal[i]) * self.effective_half_extents[i]
                   for i in range(3))

    def apply_impulse(self, impulse):
        """Kick the body (kg*m/s); wakes it up."""
        self.velocity = _add(self.velocity, _mul(_vec(impulse, "impulse"),
                                                  self.inverse_mass))
        self.sleeping = False
        return self

    def wake(self):
        self.sleeping = False
        return self

    def snapshot(self):
        return {"name": self.name, "position": self.position,
                "velocity": self.velocity, "rotation": self.rotation,
                "sleeping": self.sleeping}


class World:
    """Gravity + bodies + static colliders. Step it, or bake frames."""

    def __init__(self, gravity=(0, 0, -9.81), ground_z=0.0,
                 rest_speed=0.35, sleep_speed=0.08):
        """``ground_z=None`` removes the default ground plane."""
        self.gravity = _vec(gravity, "gravity")
        self.rest_speed = _num(rest_speed, "rest_speed", lo=0)
        self.sleep_speed = _num(sleep_speed, "sleep_speed", lo=0)
        self.bodies: list[RigidBody] = []
        self.colliders: list = []
        self.joints: list = []      # joints.py objects, solved in step()
        if ground_z is not None:
            self.colliders.append(Plane.ground(ground_z))
        self.time = 0.0
        self._counter = 0
        self.cache: dict = {}   # frame index -> baked frame (bake/clear_cache)

    # -- construction -----------------------------------------------------
    def _name(self, name, prefix):
        self._counter += 1
        return name or f"{prefix}{self._counter}"

    def add(self, body):
        if not isinstance(body, RigidBody):
            raise TypeError("add() needs a RigidBody; or use ball()/box()")
        self.bodies.append(body)
        return body

    def ball(self, position, radius=0.5, velocity=(0, 0, 0), name=None, **kw):
        return self.add(RigidBody(position, velocity, "sphere", radius=radius,
                                  name=self._name(name, "ball"), **kw))

    def box(self, position, size=(1, 1, 1), velocity=(0, 0, 0), name=None, **kw):
        s = _vec(size, "size")
        return self.add(RigidBody(position, velocity, "box",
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

    def add_static_mesh(self, vertices, faces, name="mesh"):
        """Add a triangle-mesh collider (ramp/terrain/imported shape)."""
        c = StaticMesh(tuple(vertices), tuple(faces), name)
        self.colliders.append(c); return c

    def remove(self, body):
        self.bodies.remove(body)
        return body

    def add_joint(self, joint):
        """Register a joints.py joint (hinge/slider/spring).  Its bodies
        must already be in this world.  Worlds with joints run the
        pure-Python solver (the Rust core has no joints yet)."""
        for body in (joint.a, joint.b):
            if body is not None and body not in self.bodies:
                raise ValueError(
                    f"joint body {body.name!r} is not in this world; "
                    "add it with ball()/box()/add() first")
        joint.a.sleeping = False
        if joint.b is not None:
            joint.b.sleeping = False
        self.joints.append(joint)
        return joint

    def remove_joint(self, joint):
        self.joints.remove(joint)
        return joint

    # -- simulation -------------------------------------------------------
    def step(self, dt, substeps=1):
        """Advance ``dt`` seconds; return the list of Collision events."""
        dt = _num(dt, "dt", lo=1e-9)
        substeps = int(substeps)
        if substeps < 1:
            raise ValueError("substeps must be >= 1")
        python_only = (self.joints
                       or any(b.restitution_combine != "average"
                              or b.friction_combine is not None
                              for b in self.bodies)
                       or any(b.collision_margin for b in self.bodies)
                       or any(isinstance(c, StaticMesh)
                              for c in self.colliders))
        raw = None if python_only else _rust().physics_step(
            self, dt, substeps)
        if raw is not None:      # Rust core ran the identical solver
            self.time += dt
            return [Collision(
                self.bodies[i].name,
                self.bodies[o].name if o >= 0
                else self.colliders[-1 - o].name,
                normal, impact, point)
                for i, o, normal, impact, point in raw]
        events = []
        for _ in range(substeps):
            events.extend(self._step(dt / substeps))
        self.time += dt
        return events

    def _step(self, dt):
        events, touched = [], set()
        for joint in self.joints:    # spring force / motor velocity
            joint.load = 0.0
            joint.apply_forces(dt)
        for b in self.bodies:
            if b.sleeping:
                continue
            b.velocity = _add(b.velocity, _mul(self.gravity,
                                               b.gravity_scale * dt))
            if b.drag:
                b.velocity = _mul(b.velocity, math.exp(-b.drag * dt))
            b.position = _add(b.position, _mul(b.velocity, dt))
            b.rotation = tuple((b.rotation[i] + b.angular_velocity[i] * dt)
                               % 360.0 for i in range(3))
        for b in self.bodies:
            if b.sleeping:
                continue
            for c in self.colliders:
                hit = self._vs_static(b, c)
                if hit:
                    events.append(hit); touched.add(id(b))
        for i, a in enumerate(self.bodies):
            for b in self.bodies[i + 1:]:
                if a.sleeping and b.sleeping:
                    continue
                hit = self._vs_body(a, b)
                if hit:
                    events.append(hit)
                    touched.update((id(a), id(b)))
                    a.sleeping = b.sleeping = False
        for _ in range(3 if self.joints else 0):   # positional joints
            for joint in self.joints:
                joint.solve(dt)
        for b in self.bodies:      # settle: no endless jitter on the floor
            if (id(b) in touched and b.speed <= self.sleep_speed
                    and not any(not j.broken and b in (j.a, j.b)
                                for j in self.joints)):
                b.velocity = (0.0, 0.0, 0.0)
                b.angular_velocity = (0.0, 0.0, 0.0)
                b.sleeping = True
        return events

    def _bounce(self, body, normal, other_name, point):
        """Reflect velocity off ``normal``; return a Collision or None."""
        vn = _dot(body.velocity, normal)
        if vn >= 0:                      # already moving away
            return None
        impact = -vn
        rest = 0.0 if impact <= self.rest_speed else body.bounciness
        v = _sub(body.velocity, _mul(normal, (1 + rest) * vn))
        tangent = _sub(v, _mul(normal, _dot(v, normal)))
        v = _sub(v, _mul(tangent, body.friction))
        body.velocity = v
        if rest:                         # a bounce kills some spin
            body.angular_velocity = _mul(body.angular_velocity, 0.7)
        return Collision(body.name, other_name, normal, impact, point)

    def _vs_static(self, b, c):
        if isinstance(c, Plane):
            depth = c.offset + b.extent_along(c.normal) - _dot(b.position, c.normal)
            if depth <= 0:
                return None
            b.position = _add(b.position, _mul(c.normal, depth))
            return self._bounce(b, c.normal, c.name,
                                _sub(b.position, _mul(c.normal,
                                                      b.extent_along(c.normal))))
        if isinstance(c, StaticSphere):
            if b.shape == "sphere":
                return self._sphere_vs_sphere(b, c.center, c.radius, c.name,
                                              static=True)
            return self._box_vs_sphere(b, c.center, c.radius, c.name)
        if isinstance(c, StaticMesh):
            return self._vs_mesh(b, c)
        if isinstance(c, StaticBox):
            if b.shape == "sphere":
                return self._sphere_vs_box(b, c.center, c.half_extents, c.name)
            return self._box_vs_box(b, c.center, c.half_extents, c.name,
                                    static=True)
        raise TypeError(f"unknown collider {c!r}")

    def _vs_mesh(self, b, c):
        best, best_dist = None, None
        for f in c.faces:
            q = _closest_on_triangle(b.position, *(c.vertices[i] for i in f))
            dist = _len(_sub(b.position, q))
            if best_dist is None or dist < best_dist:
                best, best_dist = q, dist
        delta = _sub(b.position, best)
        if best_dist > 1e-12:
            normal = _mul(delta, 1 / best_dist)
        else:                      # centre on the surface: face normal up-ish
            normal = (0.0, 0.0, 1.0)
        reach = b.extent_along(normal)
        if best_dist >= reach:
            return None
        b.position = _add(b.position, _mul(normal, reach - best_dist))
        return self._bounce(b, normal, c.name, best)

    def _sphere_vs_sphere(self, b, center, radius, name, static, other=None):
        delta = _sub(b.position, center)
        dist, reach = _len(delta), b.effective_radius + radius
        if other is not None:
            reach += other.collision_margin
        if dist >= reach:
            return None
        normal = _mul(delta, 1 / dist) if dist > 1e-12 else (0.0, 0.0, 1.0)
        push = reach - dist
        if static:
            b.position = _add(b.position, _mul(normal, push))
            return self._bounce(b, normal, name, _add(center, _mul(normal, radius)))
        return self._pair_impulse(b, other, normal, push)

    def _sphere_vs_box(self, b, center, half, name, other=None):
        closest = tuple(_clamp(b.position[i], center[i] - half[i],
                               center[i] + half[i]) for i in range(3))
        delta = _sub(b.position, closest)
        dist = _len(delta)
        if dist > 1e-12:
            reach = b.effective_radius + (other.collision_margin
                                          if other is not None else 0.0)
            if dist >= reach:
                return None
            normal, push = _mul(delta, 1 / dist), reach - dist
        else:                            # centre inside the box: exit nearest face
            gaps = [half[i] - abs(b.position[i] - center[i]) for i in range(3)]
            axis = min(range(3), key=lambda i: gaps[i])
            sign = 1.0 if b.position[axis] >= center[axis] else -1.0
            normal = tuple(sign if i == axis else 0.0 for i in range(3))
            push = gaps[axis] + b.effective_radius
            closest = b.position
        if other is None:
            b.position = _add(b.position, _mul(normal, push))
            return self._bounce(b, normal, name, closest)
        return self._pair_impulse(b, other, normal, push)

    def _box_vs_sphere(self, b, center, radius, name):
        # Mirror: treat the sphere centre against this box, flip the normal.
        half = b.effective_half_extents
        closest = tuple(_clamp(center[i], b.position[i] - half[i],
                               b.position[i] + half[i])
                        for i in range(3))
        delta = _sub(closest, center)    # from sphere towards box surface
        dist = _len(delta)
        if dist >= radius:
            return None
        if dist > 1e-12:
            normal, push = _mul(delta, 1 / dist), radius - dist
        else:
            normal, push = (0.0, 0.0, 1.0), radius
        b.position = _add(b.position, _mul(normal, push))
        return self._bounce(b, normal, name, closest)

    def _box_vs_box(self, b, center, half, name, static, other=None):
        eff = b.effective_half_extents
        extra = other.collision_margin if other is not None else 0.0
        overlap = [eff[i] + half[i] + extra - abs(b.position[i] - center[i])
                   for i in range(3)]
        if min(overlap) <= 0:
            return None
        axis = min(range(3), key=lambda i: overlap[i])
        sign = 1.0 if b.position[axis] >= center[axis] else -1.0
        normal = tuple(sign if i == axis else 0.0 for i in range(3))
        if static:
            b.position = _add(b.position, _mul(normal, overlap[axis]))
            return self._bounce(b, normal, name, b.position)
        return self._pair_impulse(b, other, normal, overlap[axis])

    def _vs_body(self, a, b):
        if a.shape == "sphere" and b.shape == "sphere":
            return self._sphere_vs_sphere(a, b.position, b.radius, b.name,
                                          static=False, other=b)
        if a.shape == "sphere" and b.shape == "box":
            return self._sphere_vs_box(a, b.position, b.half_extents, b.name,
                                       other=b)
        if a.shape == "box" and b.shape == "sphere":
            return self._sphere_vs_box(b, a.position, a.half_extents, a.name,
                                       other=a)
        return self._box_vs_box(a, b.position, b.half_extents, b.name,
                                static=False, other=b)

    def _pair_impulse(self, a, b, normal, push):
        """Separate a/b along normal (a is on the +normal side) and bounce."""
        total_inv = a.inverse_mass + b.inverse_mass
        a.position = _add(a.position, _mul(normal, push * a.inverse_mass / total_inv))
        b.position = _sub(b.position, _mul(normal, push * b.inverse_mass / total_inv))
        rel = _dot(_sub(a.velocity, b.velocity), normal)
        if rel >= 0:
            return None
        rest = (0.0 if -rel <= self.rest_speed else
                combine_value(a.bounciness, b.bounciness,
                              a.restitution_combine))
        j = -(1 + rest) * rel / total_inv
        a.velocity = _add(a.velocity, _mul(normal, j * a.inverse_mass))
        b.velocity = _sub(b.velocity, _mul(normal, j * b.inverse_mass))
        if a.friction_combine is not None or b.friction_combine is not None:
            # Coulomb pair friction: cut tangential relative velocity by
            # the combined mu, capped at mu * normal impulse.
            mu = combine_value(a.friction, b.friction,
                               a.friction_combine or b.friction_combine)
            rel_v = _sub(a.velocity, b.velocity)
            rel_t = _sub(rel_v, _mul(normal, _dot(rel_v, normal)))
            jt = _mul(rel_t, -mu / total_inv)
            cap = mu * j
            if _len(jt) > cap and _len(jt) > 0:
                jt = _mul(jt, cap / _len(jt))
            a.velocity = _add(a.velocity, _mul(jt, a.inverse_mass))
            b.velocity = _sub(b.velocity, _mul(jt, b.inverse_mass))
        return Collision(a.name, b.name, normal, -rel,
                         _mul(_add(a.position, b.position), 0.5))

    def bake(self, duration=2.0, fps=24, substeps=1, store=True):
        """Simulate and return per-frame positions, ready to animate from.

        ``[{"time": t, "bodies": {name: (x,y,z)}, "rotations": {...}}]``
        including frame 0, so ``round(duration*fps)+1`` frames.  Advances
        the world.  With ``store`` the frames also land in ``self.cache``
        as ``{frame_index: frame}`` (see cache_frames/clear_cache).
        """
        duration = _num(duration, "duration", lo=0)
        fps = _num(fps, "fps", lo=1e-9)
        frames = [self._frame()]
        for _ in range(round(duration * fps)):
            self.step(1.0 / fps, substeps=substeps)
            frames.append(self._frame())
        if store:
            self.cache = {i: frame for i, frame in enumerate(frames)}
        return frames

    def cache_frames(self):
        """Baked frames as ``{frame_index: frame}`` ({} before a bake)."""
        return dict(self.cache)

    def cached_frame(self, index):
        """One baked frame by index; KeyError if not cached."""
        return self.cache[int(index)]

    def clear_cache(self):
        """Drop baked frames; returns how many were dropped."""
        dropped = len(self.cache)
        self.cache = {}
        return dropped

    def _frame(self):
        return {"time": self.time,
                "bodies": {b.name: b.position for b in self.bodies},
                "rotations": {b.name: b.rotation for b in self.bodies}}


# ---------------------------------------------------------------- particles
@dataclass
class Particle:
    position: Vec
    velocity: Vec
    age: float = 0.0
    lifetime: float = 1.0
    size: float = 0.05
    color: str = "#ffffff"
    stretch: float = 1.0       # render hint: rain streaks stretch along motion
    phase: float = 0.0         # sway phase (snow)

    @property
    def alive(self): return self.age < self.lifetime

    @property
    def alpha(self):
        """1 for most of life, fading in the last 25% (and first 5%)."""
        t = self.age / self.lifetime if self.lifetime else 1.0
        return _clamp(min(t / 0.05 if t < 0.05 else 1.0,
                          (1 - t) / 0.25 if t > 0.75 else 1.0), 0.0, 1.0)


@dataclass
class Emitter:
    """Deterministic particle emitter. Use a preset, then step()/bake().

    ``rate`` particles/second (0 + ``burst(n)`` for explosions),
    ``spawn_box`` half-extents of the spawn volume around ``origin``,
    ``ground_action``: "kill" | "bounce" | "rest" | "none".
    """
    origin: Vec = (0.0, 0.0, 0.0)
    rate: float = 60.0
    lifetime: object = (0.8, 1.6)
    speed: object = (1.0, 3.0)
    direction: Vec = (0.0, 0.0, 1.0)
    spread_degrees: float = 25.0
    gravity: Vec = (0.0, 0.0, -9.81)
    drag: float = 0.0
    wind: Vec = (0.0, 0.0, 0.0)
    size: object = (0.03, 0.07)
    color: str = "#ffffff"
    spawn_box: Vec = (0.0, 0.0, 0.0)
    emit_shape: str = "box"           # box|disc|sphere|point (spawn area)
    emit_radius: float = 1.0          # disc/sphere radius, metres
    max_particles: int = 5000
    seed: int = 0
    ground_z: object = 0.0            # None disables the floor
    ground_action: str = "kill"
    bounce: float = 0.45
    stretch: float = 1.0
    sway: float = 0.0                 # sideways sine amplitude, m/s (snow)
    sway_frequency: float = 1.6
    particles: list = field(default_factory=list, init=False)
    _rng: object = field(default=None, init=False, repr=False)
    _carry: float = field(default=0.0, init=False, repr=False)
    time: float = field(default=0.0, init=False)

    def __post_init__(self):
        self.origin = _vec(self.origin, "origin")
        self.direction = _unit(_vec(self.direction, "direction"))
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
        self.stretch = _num(self.stretch, "stretch", lo=0)
        self.sway = _num(self.sway, "sway", lo=0)
        self.max_particles = int(self.max_particles)
        if self.max_particles < 1:
            raise ValueError("max_particles must be >= 1")
        if self.ground_action not in ("kill", "bounce", "rest", "none"):
            raise ValueError("ground_action must be kill|bounce|rest|none")
        if self.ground_z is not None:
            self.ground_z = _num(self.ground_z, "ground_z")
        if self.emit_shape not in ("box", "disc", "sphere", "point"):
            raise ValueError("emit_shape must be box|disc|sphere|point")
        self.emit_radius = _num(self.emit_radius, "emit_radius", lo=0)
        self.cache: dict = {}
        self._rng = random.Random(self.seed)

    # -- presets ----------------------------------------------------------
    @classmethod
    def rain(cls, center=(0, 0, 8), size=(20, 20), rate=400, seed=0, **kw):
        """Fast pale streaks falling straight down over a rectangle."""
        try:
            w, d = (float(v) for v in size)
        except (TypeError, ValueError):
            w = d = float(size)
        return cls(origin=(center[0], center[1], center[2]), rate=rate,
                   lifetime=(1.2, 2.0), speed=(9, 13), direction=(0, 0, -1),
                   spread_degrees=2, gravity=(0, 0, -2), size=(0.015, 0.03),
                   color="#bcd6e8", spawn_box=(w / 2, d / 2, 0.5),
                   stretch=8.0, ground_action="kill", seed=seed, **kw)

    @classmethod
    def sparks(cls, origin=(0, 0, 0.2), rate=160, seed=0, **kw):
        """Orange burst fountain; bounce off the floor. Try burst(200)."""
        return cls(origin=origin, rate=rate, lifetime=(0.35, 1.1),
                   speed=(2.5, 6.5), direction=(0, 0, 1), spread_degrees=55,
                   gravity=(0, 0, -9.81), drag=0.7, size=(0.015, 0.04),
                   color="#ffb347", ground_action="bounce", bounce=0.45,
                   stretch=3.0, seed=seed, **kw)

    @classmethod
    def snow(cls, center=(0, 0, 7), size=(20, 20), rate=120, seed=0, **kw):
        """Slow white flakes with sideways sway, settling on the ground."""
        try:
            w, d = (float(v) for v in size)
        except (TypeError, ValueError):
            w = d = float(size)
        return cls(origin=(center[0], center[1], center[2]), rate=rate,
                   lifetime=(7, 12), speed=(0.5, 1.1), direction=(0, 0, -1),
                   spread_degrees=12, gravity=(0, 0, -0.25), drag=0.4,
                   size=(0.035, 0.09), color="#ffffff",
                   spawn_box=(w / 2, d / 2, 0.5), sway=0.35,
                   ground_action="rest", seed=seed, **kw)

    # -- emission ---------------------------------------------------------
    def _spawn_one(self):
        rng = self._rng
        # Random direction inside a cone around self.direction.
        spread = math.radians(self.spread_degrees)
        cos_t = 1 - rng.random() * (1 - math.cos(spread)) if spread else 1.0
        sin_t = math.sqrt(max(0.0, 1 - cos_t * cos_t))
        phi = rng.uniform(0, 2 * math.pi)
        # Orthonormal basis around direction.
        helper = (0, 0, 1) if abs(self.direction[2]) < 0.9 else (1, 0, 0)
        u = _unit((self.direction[1] * helper[2] - self.direction[2] * helper[1],
                   self.direction[2] * helper[0] - self.direction[0] * helper[2],
                   self.direction[0] * helper[1] - self.direction[1] * helper[0]))
        v = (self.direction[1] * u[2] - self.direction[2] * u[1],
             self.direction[2] * u[0] - self.direction[0] * u[2],
             self.direction[0] * u[1] - self.direction[1] * u[0])
        direction = _add(_mul(self.direction, cos_t),
                         _mul(_add(_mul(u, math.cos(phi)),
                                   _mul(v, math.sin(phi))), sin_t))
        speed = rng.uniform(*self.speed)
        if self.emit_shape == "disc":
            # Uniform over the disc AREA (sqrt), in the XY plane at origin.
            r = self.emit_radius * math.sqrt(rng.random())
            theta = rng.uniform(0, 2 * math.pi)
            pos = (self.origin[0] + r * math.cos(theta),
                   self.origin[1] + r * math.sin(theta), self.origin[2])
        elif self.emit_shape == "sphere":
            # Uniform in the ball volume (cube-root radius).
            r = self.emit_radius * rng.random() ** (1 / 3)
            z = rng.uniform(-1, 1)
            theta = rng.uniform(0, 2 * math.pi)
            ring = r * math.sqrt(max(0.0, 1 - z * z))
            pos = (self.origin[0] + ring * math.cos(theta),
                   self.origin[1] + ring * math.sin(theta),
                   self.origin[2] + r * z)
        elif self.emit_shape == "point":
            pos = self.origin
        else:  # box: legacy spawn volume, same RNG sequence as before
            pos = tuple(self.origin[i] + rng.uniform(-self.spawn_box[i],
                                                      self.spawn_box[i])
                        for i in range(3))
        self.particles.append(Particle(
            position=pos, velocity=_mul(direction, speed),
            lifetime=rng.uniform(*self.lifetime),
            size=rng.uniform(*self.size), color=self.color,
            stretch=self.stretch, phase=rng.uniform(0, 2 * math.pi)))

    def burst(self, count):
        """Emit ``count`` particles right now (explosion, splash, confetti)."""
        count = int(count)
        if count < 0:
            raise ValueError("count must be >= 0")
        for _ in range(min(count, self.max_particles - len(self.particles))):
            self._spawn_one()
        return self

    def prewarm(self, seconds, dt=1 / 30):
        """Run ahead so rain/snow already fills the frame at t=0."""
        seconds = _num(seconds, "seconds", lo=0)
        steps = round(seconds / dt)
        for _ in range(steps):
            self.step(dt)
        self.time = 0.0
        return self

    def step(self, dt):
        dt = _num(dt, "dt", lo=1e-9)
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
            if (self.ground_z is not None and self.ground_action != "none"
                    and p.position[2] <= self.ground_z and p.velocity[2] < 0):
                if self.ground_action == "kill":
                    continue
                z = self.ground_z
                p.position = (p.position[0], p.position[1], z)
                if self.ground_action == "bounce":
                    p.velocity = (p.velocity[0] * 0.8, p.velocity[1] * 0.8,
                                  -p.velocity[2] * self.bounce)
                else:  # rest: settle and fade out by lifetime
                    p.velocity = (0.0, 0.0, 0.0)
            kept.append(p)
        self.particles = kept
        return self

    def positions(self):
        return [p.position for p in self.particles]

    def snapshot(self):
        return [{"position": p.position, "velocity": p.velocity,
                 "size": p.size, "color": p.color, "alpha": p.alpha,
                 "stretch": p.stretch} for p in self.particles]

    def bake(self, duration=2.0, fps=24, store=True):
        """Advance and return ``[{time, particles: [snapshot...]}]``
        (frame 0 included); also stored as ``{index: frame}`` cache."""
        duration = _num(duration, "duration", lo=0)
        fps = _num(fps, "fps", lo=1e-9)
        frames = [{"time": self.time, "particles": self.snapshot()}]
        for _ in range(round(duration * fps)):
            self.step(1.0 / fps)
            frames.append({"time": self.time, "particles": self.snapshot()})
        if store:
            self.cache = {i: frame for i, frame in enumerate(frames)}
        return frames

    def cache_frames(self):
        return dict(self.cache)

    def clear_cache(self):
        dropped = len(self.cache)
        self.cache = {}
        return dropped

    def __len__(self):
        return len(self.particles)


def rain(**kw): return Emitter.rain(**kw)
def sparks(**kw): return Emitter.sparks(**kw)
def snow(**kw): return Emitter.snow(**kw)


# ---------------------------------------------------------------- scatter
@dataclass(frozen=True)
class Placement:
    """One instanced copy: where, turned how (degrees), how big."""
    position: Vec
    rotation: Vec = (0.0, 0.0, 0.0)
    scale: float = 1.0
    index: int = 0

    def as_dict(self):
        return {"position": self.position, "rotation": self.rotation,
                "scale": self.scale, "index": self.index}


def _placement(rng, x, y, z, index, scale_range, yaw_range, tilt_range):
    return Placement(
        position=(x, y, z),
        rotation=(rng.uniform(-tilt_range, tilt_range),
                  rng.uniform(-tilt_range, tilt_range),
                  rng.uniform(*yaw_range)),
        scale=rng.uniform(*scale_range), index=index)


def scatter(count, center=(0, 0, 0), size=(20, 20), radius=None, shape=None,
            seed=0, min_distance=0.0, avoid=(), avoid_rects=(), z=None,
            height=None, scale_range=(0.8, 1.2), yaw_range=(0, 360),
            tilt=0.0, attempts=200):
    """Deterministic random placements: forest, rocks, crowd, stars...

    Rectangle ``size=(w, d)`` around ``center``, or a disc/ring with
    ``radius=r`` (``shape="ring"`` puts them on the circle).  ``avoid`` is
    ``[(x, y, r), ...]`` clearings, ``avoid_rects`` is
    ``[(cx, cy, w, d), ...]``.  ``height(x, y) -> z`` follows terrain;
    otherwise ``z`` (default ``center[2]``).  Raises if ``min_distance``
    cannot be satisfied -- it never silently returns fewer/clumped points.
    """
    count = int(count)
    if count < 0:
        raise ValueError("count must be >= 0")
    center = _vec(center, "center")
    scale_range = _range(scale_range, "scale_range", lo=1e-9)
    yaw_range = _range(yaw_range, "yaw_range")
    tilt = _num(tilt, "tilt", lo=0)
    min_distance = _num(min_distance, "min_distance", lo=0)
    shape = shape or ("disc" if radius is not None else "rect")
    if shape not in ("rect", "disc", "ring"):
        raise ValueError("shape must be rect|disc|ring")
    if shape in ("disc", "ring"):
        radius = _num(radius, "radius", lo=1e-9)
    else:
        try:
            w, d = (float(v) for v in size)
        except (TypeError, ValueError) as exc:
            raise ValueError("size must be (width, depth)") from exc
        if w <= 0 or d <= 0:
            raise ValueError("size must be positive")
    avoid = [(float(a[0]), float(a[1]), _num(a[2], "avoid radius", lo=0))
             for a in avoid]
    rects = [(float(r[0]), float(r[1]), float(r[2]), float(r[3]))
             for r in avoid_rects]
    base_z = center[2] if z is None else _num(z, "z")
    rng = random.Random(seed)
    placed, cells = [], {}
    cell = min_distance or 1.0

    def too_close(x, y):
        if not min_distance:
            return False
        cx, cy = int(x // cell), int(y // cell)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for px, py in cells.get((cx + i, cy + j), ()):
                    if (px - x) ** 2 + (py - y) ** 2 < min_distance ** 2:
                        return True
        return False

    for index in range(count):
        for _ in range(int(attempts)):
            if shape == "rect":
                x = center[0] + rng.uniform(-w / 2, w / 2)
                y = center[1] + rng.uniform(-d / 2, d / 2)
            elif shape == "disc":
                r = radius * math.sqrt(rng.random())
                a = rng.uniform(0, 2 * math.pi)
                x, y = center[0] + r * math.cos(a), center[1] + r * math.sin(a)
            else:
                a = rng.uniform(0, 2 * math.pi)
                x = center[0] + radius * math.cos(a)
                y = center[1] + radius * math.sin(a)
            if any((x - ax) ** 2 + (y - ay) ** 2 < ar ** 2
                   for ax, ay, ar in avoid):
                continue
            if any(abs(x - cx) < rw / 2 and abs(y - cy) < rd / 2
                   for cx, cy, rw, rd in rects):
                continue
            if too_close(x, y):
                continue
            zz = float(height(x, y)) if height else base_z
            if not math.isfinite(zz):
                raise ValueError("height() must return a finite number")
            placed.append(_placement(rng, x, y, zz, index,
                                     scale_range, yaw_range, tilt))
            cells.setdefault((int(x // cell), int(y // cell)),
                             []).append((x, y))
            break
        else:
            raise ValueError(
                f"could not place point {index + 1}/{count}: area too small "
                f"for min_distance={min_distance} / avoid zones "
                f"(placed {len(placed)}); enlarge the area or relax spacing")
    return placed


def grid(rows, cols, spacing=2.0, center=(0, 0, 0), jitter=0.0, seed=0,
         scale_range=(1.0, 1.0), yaw_range=(0, 0), tilt=0.0, height=None):
    """Regular grid of placements (orchard, pillars, seats), optional jitter."""
    rows, cols = int(rows), int(cols)
    if rows < 1 or cols < 1:
        raise ValueError("rows and cols must be >= 1")
    try:
        sx, sy = (float(v) for v in spacing)
    except (TypeError, ValueError):
        sx = sy = _num(spacing, "spacing", lo=1e-9)
    if sx <= 0 or sy <= 0:
        raise ValueError("spacing must be positive")
    center = _vec(center, "center")
    jitter = _num(jitter, "jitter", lo=0)
    scale_range = _range(scale_range, "scale_range", lo=1e-9)
    yaw_range = _range(yaw_range, "yaw_range")
    rng = random.Random(seed)
    out, index = [], 0
    for r in range(rows):
        for c in range(cols):
            x = center[0] + (c - (cols - 1) / 2) * sx + rng.uniform(-jitter, jitter)
            y = center[1] + (r - (rows - 1) / 2) * sy + rng.uniform(-jitter, jitter)
            z = float(height(x, y)) if height else center[2]
            out.append(_placement(rng, x, y, z, index,
                                  scale_range, yaw_range, _num(tilt, "tilt", lo=0)))
            index += 1
    return out


def ring(count, radius=5.0, center=(0, 0, 0), seed=0, jitter=0.0,
         face_center=False, scale_range=(1.0, 1.0), height=None):
    """Evenly spaced circle (standing stones, lamps); optionally face inward."""
    count = int(count)
    if count < 1:
        raise ValueError("count must be >= 1")
    radius = _num(radius, "radius", lo=1e-9)
    center = _vec(center, "center")
    jitter = _num(jitter, "jitter", lo=0)
    scale_range = _range(scale_range, "scale_range", lo=1e-9)
    rng = random.Random(seed)
    out = []
    for i in range(count):
        a = 2 * math.pi * i / count
        r = radius + rng.uniform(-jitter, jitter)
        x, y = center[0] + r * math.cos(a), center[1] + r * math.sin(a)
        yaw = math.degrees(a) + 180 if face_center else rng.uniform(0, 360)
        z = float(height(x, y)) if height else center[2]
        out.append(Placement((x, y, z), (0.0, 0.0, yaw % 360.0),
                             rng.uniform(*scale_range), i))
    return out


def add_to_scene(scene, mesh, material, placements, casts_shadow=True):
    """Instance ``mesh``/``material`` at every placement via Ashen's
    ``scene.add(mesh, material, position=, rotation=, scale=)``.
    Returns the created instances."""
    add = getattr(scene, "add", None)
    if not callable(add):
        raise TypeError("scene must provide add(mesh, material, ...)")
    return [add(mesh, material, position=p.position, rotation=p.rotation,
                scale=p.scale, casts_shadow=casts_shadow)
            for p in placements]


# ================================================================ breadth
# Blender rigid-body / particle sub-features as small composable helpers.
# All O(n) queries/presets on public state; the hot solver step itself
# already runs in the Rust core (rust_accel) when present.

def body_volume(body):
    """Volume m^3 of a body's collision shape (sphere or box)."""
    if body.shape == "sphere":
        return 4.0 / 3.0 * math.pi * body.radius ** 3
    h = body.half_extents
    return 8.0 * h[0] * h[1] * h[2]


def body_inertia(body):
    """Diagonal inertia tensor (kg m^2) about the centre: solid sphere
    2/5 m r^2, solid box m/3 (hy^2+hz^2) etc. (Blender mass properties)."""
    m = body.mass
    if body.shape == "sphere":
        i = 0.4 * m * body.radius ** 2
        return (i, i, i)
    hx, hy, hz = body.half_extents
    return (m / 3.0 * (hy * hy + hz * hz),
            m / 3.0 * (hx * hx + hz * hz),
            m / 3.0 * (hx * hx + hy * hy))


def apply_density(body, density):
    """Set mass from material density kg/m^3 (water 1000, steel 7850)."""
    body.mass = _num(density, "density", lo=1e-9) * body_volume(body)
    return body


def world_momentum(world):
    """Total linear momentum (kg m/s) of all bodies."""
    return tuple(sum(b.mass * b.velocity[i] for b in world.bodies)
                 for i in range(3))


def center_of_mass(world):
    """Mass-weighted centre of all bodies (None when empty)."""
    total = sum(b.mass for b in world.bodies)
    if not total:
        return None
    return tuple(sum(b.mass * b.position[i] for b in world.bodies) / total
                 for i in range(3))


def world_energy(world):
    """{kinetic, potential, total} joules; potential vs ground z=0
    along -gravity (m * |g| * height above the gravity-zero plane)."""
    kinetic = sum(0.5 * b.mass * _dot(b.velocity, b.velocity)
                  for b in world.bodies)
    potential = -sum(b.mass * _dot(world.gravity, b.position)
                     for b in world.bodies)
    return {"kinetic": kinetic, "potential": potential,
            "total": kinetic + potential}


def explosion(world, center, power=10.0, radius=5.0, upward=0.3):
    """Radial impulse with linear falloff (Blender force-field blast).
    ``power`` is impulse kg m/s at the centre for a 1 kg body scaled by
    1/mass via apply_impulse; ``upward`` adds lift. Returns bodies hit."""
    center = _vec(center, "center")
    power = _num(power, "power", lo=0)
    radius = _num(radius, "radius", lo=1e-9)
    hit = []
    for body in world.bodies:
        delta = _sub(body.position, center)
        dist = _len(delta)
        if dist > radius:
            continue
        direction = _mul(delta, 1.0 / dist) if dist > 1e-9 else (0, 0, 1)
        direction = _add(direction, (0.0, 0.0, float(upward)))
        falloff = 1.0 - dist / radius
        body.apply_impulse(_mul(direction, power * falloff))
        hit.append(body)
    return hit


def bodies_in_sphere(world, center, radius):
    """Bodies whose centre is within ``radius`` of ``center``."""
    center = _vec(center, "center")
    radius = _num(radius, "radius", lo=0)
    return [b for b in world.bodies
            if _len(_sub(b.position, center)) <= radius]


def bodies_in_box(world, minimum, maximum):
    """Bodies whose centre lies inside the AABB minimum..maximum."""
    lo, hi = _vec(minimum, "minimum"), _vec(maximum, "maximum")
    return [b for b in world.bodies
            if all(lo[i] <= b.position[i] <= hi[i] for i in range(3))]


def sleep_bodies(world, speed=None):
    """Force-sleep bodies slower than ``speed`` (default world sleep
    speed); returns how many slept. Blender rigid-body sleeping."""
    limit = world.sleep_speed if speed is None else _num(speed, "speed", lo=0)
    count = 0
    for body in world.bodies:
        if not body.sleeping and body.speed <= limit:
            body.sleeping = True
            body.velocity = (0.0, 0.0, 0.0)
            count += 1
    return count


def wake_bodies(world):
    """Wake every sleeping body; returns how many woke."""
    count = 0
    for body in world.bodies:
        if body.sleeping:
            body.wake()
            count += 1
    return count


def raycast_world(world, origin, direction, max_distance=100.0):
    """Nearest body hit by a ray: {body, distance, point} or None.
    Analytic sphere/AABB intersection (Blender ray-cast query)."""
    origin = _vec(origin, "origin")
    direction = _unit(_vec(direction, "direction"), "direction")
    max_distance = _num(max_distance, "max_distance", lo=1e-9)
    best = None
    for body in world.bodies:
        if body.shape == "sphere":
            oc = _sub(origin, body.position)
            b = _dot(oc, direction)
            c = _dot(oc, oc) - body.radius ** 2
            disc = b * b - c
            if disc < 0:
                continue
            t = -b - math.sqrt(disc)
            if t < 0:
                t = -b + math.sqrt(disc)
        else:
            t_lo, t_hi = 0.0, max_distance
            ok = True
            for i in range(3):
                lo = body.position[i] - body.half_extents[i]
                hi = body.position[i] + body.half_extents[i]
                if abs(direction[i]) < 1e-12:
                    if origin[i] < lo or origin[i] > hi:
                        ok = False
                        break
                    continue
                t1 = (lo - origin[i]) / direction[i]
                t2 = (hi - origin[i]) / direction[i]
                t_lo = max(t_lo, min(t1, t2))
                t_hi = min(t_hi, max(t1, t2))
                if t_lo > t_hi:
                    ok = False
                    break
            if not ok:
                continue
            t = t_lo
        if 0 <= t <= max_distance and (best is None or t < best[0]):
            best = (t, body)
    if best is None:
        return None
    t, body = best
    return {"body": body, "distance": t,
            "point": _add(origin, _mul(direction, t))}


def ballistic_trajectory(position, velocity, gravity=(0, 0, -9.81),
                         duration=2.0, steps=24):
    """Analytic projectile arc points (aim preview, no collisions)."""
    position, velocity = _vec(position), _vec(velocity, "velocity")
    gravity = _vec(gravity, "gravity")
    duration = _num(duration, "duration", lo=0)
    steps = max(1, int(steps))
    return [_add(position, _add(_mul(velocity, t),
                                 _mul(gravity, 0.5 * t * t)))
            for t in (duration * i / steps for i in range(steps + 1))]


def smoke(origin=(0, 0, 0.2), rate=60, seed=0, **kw):
    """Slow rising grey puffs (particle smoke preset)."""
    return Emitter(origin=origin, rate=rate, lifetime=(2.0, 4.0),
                   speed=(0.6, 1.2), direction=(0, 0, 1),
                   spread_degrees=18, gravity=(0, 0, 0.6), drag=0.5,
                   size=(0.15, 0.35), color="#9aa0a6",
                   ground_action="none", seed=seed, **kw)


def fire(origin=(0, 0, 0.1), rate=140, seed=0, **kw):
    """Fast short-lived orange flames rising and shrinking by alpha."""
    return Emitter(origin=origin, rate=rate, lifetime=(0.35, 0.8),
                   speed=(1.6, 3.0), direction=(0, 0, 1),
                   spread_degrees=16, gravity=(0, 0, 2.2), drag=0.4,
                   size=(0.06, 0.16), color="#ff7a1a",
                   ground_action="none", stretch=1.6, seed=seed, **kw)


def confetti(origin=(0, 0, 3), rate=0, seed=0, **kw):
    """Fluttering coloured bits; burst(n) to pop. Colour per-particle
    cycles a party palette via recolour_confetti()."""
    return Emitter(origin=origin, rate=rate, lifetime=(2.5, 4.5),
                   speed=(1.5, 4.0), direction=(0, 0, 1),
                   spread_degrees=70, gravity=(0, 0, -3.2), drag=1.1,
                   size=(0.03, 0.06), color="#ff4d6d",
                   ground_action="rest", sway=0.8, seed=seed, **kw)


CONFETTI_PALETTE = ("#ff4d6d", "#ffd166", "#06d6a0", "#4cc9f0", "#b388ff")


def recolour_confetti(emitter, palette=CONFETTI_PALETTE):
    """Cycle palette colours over live particles; returns count."""
    for i, particle in enumerate(emitter.particles):
        particle.color = palette[i % len(palette)]
    return len(emitter.particles)


def kill_particles_in_box(emitter, minimum, maximum):
    """Remove particles inside an AABB (particle kill volume);
    returns how many were removed."""
    lo, hi = _vec(minimum, "minimum"), _vec(maximum, "maximum")
    before = len(emitter.particles)
    emitter.particles = [
        p for p in emitter.particles
        if not all(lo[i] <= p.position[i] <= hi[i] for i in range(3))]
    return before - len(emitter.particles)


__all__ += ["body_volume", "body_inertia", "apply_density",
            "world_momentum", "center_of_mass", "world_energy",
            "explosion", "bodies_in_sphere", "bodies_in_box",
            "sleep_bodies", "wake_bodies", "raycast_world",
            "ballistic_trajectory", "smoke", "fire", "confetti",
            "CONFETTI_PALETTE", "recolour_confetti",
            "kill_particles_in_box"]


# ---------------------------------------------------------------- disk cache
def _disk_cache():
    try:
        from . import disk_cache
    except ImportError:
        import disk_cache
    return disk_cache


def bake_world_cached(world_factory, root, spec, duration=2.0, fps=24,
                      substeps=1, name="physics"):
    """Bake a World to the disk cache with resume; return (frames, stats).

    ``world_factory()`` must return a fresh, deterministic World (same
    bodies every call).  Frame ``i`` is produced by replaying that world
    ``i`` steps, so a resumed bake recomputes only missing/corrupt
    frames and reuses the rest verbatim (stats computed/reused).
    Changing anything in ``spec`` starts a fresh cache directory.
    Frames are JSON-shaped: bodies/rotations values are [x, y, z] lists.
    """
    duration = _num(duration, "duration", lo=0)
    fps = _num(fps, "fps", lo=1e-9)
    total = round(duration * fps) + 1

    def producer(index):
        world = world_factory()
        for _ in range(index):
            world.step(1.0 / fps, substeps=substeps)
        frame = world._frame()
        return {"time": frame["time"],
                "bodies": {k: list(v) for k, v in frame["bodies"].items()},
                "rotations": {k: list(v)
                              for k, v in frame["rotations"].items()}}

    return _disk_cache().resume_bake(root, spec, total, producer, name=name)


def bake_emitter_cached(emitter_factory, root, spec, duration=2.0, fps=24,
                        name="particles"):
    """Particle version of bake_world_cached (deterministic emitter)."""
    duration = _num(duration, "duration", lo=0)
    fps = _num(fps, "fps", lo=1e-9)
    total = round(duration * fps) + 1

    def producer(index):
        emitter = emitter_factory()
        for _ in range(index):
            emitter.step(1.0 / fps)
        return {"time": emitter.time, "particles": [
            {**p, "position": list(p["position"]),
             "velocity": list(p["velocity"])} for p in emitter.snapshot()]}

    return _disk_cache().resume_bake(root, spec, total, producer, name=name)
