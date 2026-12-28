"""Force fields for Ashen particles + rigid bodies (Blender-style, Z-up).

One call each, deterministic, stdlib only::

    from force_fields import turbulence, vortex, magnet, step_with_fields
    from physics import Emitter, World

    smoke = Emitter(origin=(0, 0, 0.2), rate=200, seed=1)
    fields = [turbulence(strength=6, size=1.5, seed=3),
              vortex(center=(0, 0, 0), strength=8, inflow=1.5, lift=2)]
    for _ in range(48):
        step_with_fields(smoke, fields, 1 / 24)   # tornado smoke

    world = World()
    ball = world.ball((2, 0, 1), radius=0.3)
    step_with_fields(world, [magnet(center=(0, 0, 1), strength=30)], 1 / 24)

A field is anything with ``acceleration(position, velocity, time,
charge=1.0) -> (ax, ay, az)`` in m/s^2.  Fields compose by summation
(``FieldStack`` or just pass a list).  ``charge`` is the particle/body
charge: magnetic fields scale with it, so opposite charges move opposite
ways; turbulence/vortex ignore it.  Rigid bodies read an optional
``charge`` attribute (default 1.0).

Also: harmonic (spring-to-point/shell), charge (Coulomb), drag
(linear+quadratic), lennard_jones (repel-inside/attract-outside),
curve_guide (pull to a polyline + flow along it), boid (seek/flee
steering with arrival), weighted (effector weight + time envelope
around any field) -- the rest of Blender's force-field list.

Honest limits: fields are analytic (no fluid solver, no self-collision,
no field-object collision); turbulence is a divergence-free curl of a
sinusoidal potential, not Navier-Stokes; magnetic "pole" mode is a
softened inverse-power attractor/repulsor, "lorentz" mode is the real
q*(v x B) for a uniform B.  Nothing here moves a sleeping body unless
the field acceleration is nonzero (then it wakes, like a real push).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

__all__ = [
    "TurbulenceField", "VortexField", "MagneticField", "WindField",
    "AttractorField", "HarmonicField", "ChargeField", "DragField",
    "LennardJonesField", "CurveGuideField", "BoidField", "WeightedField",
    "FieldStack", "turbulence", "vortex", "magnet",
    "wind", "attractor", "harmonic", "charge", "drag", "lennard_jones",
    "curve_guide", "boid", "weighted", "tornado", "apply_fields",
    "step_with_fields", "bake_with_fields", "sample_field", "falloff",
]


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


def _add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _len(a): return math.sqrt(_dot(a, a))
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _unit(a, name="direction"):
    n = _len(a)
    if n < 1e-12:
        raise ValueError(f"{name} must have nonzero length")
    return _mul(a, 1.0 / n)


def _falloff(distance, radius, power=1.0):
    """Blender-style smooth falloff: 1 at centre -> 0 at radius (None=off).

    Smoothstep-shaped so fields fade instead of cutting off; ``power``
    sharpens (>1) or softens (<1) the curve.
    """
    if radius is None:
        return 1.0
    if distance >= radius:
        return 0.0
    t = 1.0 - distance / radius
    smooth = t * t * (3.0 - 2.0 * t)
    return smooth ** power if power != 1.0 else smooth


def falloff(distance, radius, power=1.0):
    """Public smooth field falloff: 1 at centre -> 0 at ``radius``
    (``radius=None`` means no falloff).  Same curve every field uses."""
    return _falloff(_num(distance, "distance", lo=0),
                    None if radius is None else _num(radius, "radius", lo=1e-9),
                    _num(power, "power", lo=1e-9))


class _Falloff:
    """Shared radius/power validation for centred fields."""
    def _init_falloff(self):
        if self.radius is not None:
            self.radius = _num(self.radius, "radius", lo=1e-9)
        self.falloff_power = _num(self.falloff_power, "falloff_power", lo=1e-9)


# ---------------------------------------------------------------- fields
@dataclass
class TurbulenceField(_Falloff):
    """Swirling noise acceleration (smoke curl, dust, underwater drift).

    Curl of a sinusoidal potential => divergence-free: it stirs without
    creating sources/sinks, so particles neither pile up nor vanish.
    ``size`` is the swirl wavelength in metres, ``flow`` how fast the
    pattern itself evolves (0 = frozen field), ``octaves`` adds finer
    detail at half size / half strength each.
    """
    strength: float = 5.0
    size: float = 2.0
    center: tuple = (0.0, 0.0, 0.0)
    radius: object = None            # None = everywhere
    falloff_power: float = 1.0
    flow: float = 0.35
    octaves: int = 2
    seed: int = 0
    _waves: list = field(default_factory=list, init=False, repr=False)

    def __post_init__(self):
        self.strength = _num(self.strength, "strength")
        self.size = _num(self.size, "size", lo=1e-9)
        self.center = _vec(self.center, "center")
        self.flow = _num(self.flow, "flow", lo=0)
        self.octaves = max(1, min(6, int(self.octaves)))
        self._init_falloff()
        rng = random.Random(self.seed)
        # Per octave: 3 potential waves (axis, phase, time-rate).
        for octave in range(self.octaves):
            waves = []
            for _ in range(3):
                axis = _unit((rng.uniform(-1, 1), rng.uniform(-1, 1),
                              rng.uniform(-1, 1)), "wave axis")
                waves.append((axis, rng.uniform(0, 2 * math.pi),
                              rng.uniform(0.6, 1.4)))
            self._waves.append(waves)

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0, charge=1.0):
        p = _sub(_vec(position, "position"), self.center)
        fade = _falloff(_len(p), self.radius, self.falloff_power)
        if fade == 0.0 or self.strength == 0.0:
            return (0.0, 0.0, 0.0)
        total = (0.0, 0.0, 0.0)
        amp, k = 1.0, 2 * math.pi / self.size
        for waves in self._waves:
            # Vector potential A_i = sin(k*a_i.p + phase_i + flow*t*rate_i);
            # acceleration = curl(A), divergence-free by construction.
            grads = []
            for axis, phase, rate in waves:
                arg = k * _dot(axis, p) + phase + self.flow * time * rate
                grads.append(_mul(axis, k * math.cos(arg)))
            curl = (grads[2][1] - grads[1][2],
                    grads[0][2] - grads[2][0],
                    grads[1][0] - grads[0][1])
            total = _add(total, _mul(curl, amp))
            amp *= 0.5
            k *= 2.0
        # Normalise: |cross| <= k per wave; scale so strength ~ peak m/s^2.
        scale = self.strength * fade / (2 * math.pi / self.size) / 3.0
        return _mul(total, scale)


@dataclass
class VortexField(_Falloff):
    """Rotation around an axis: tornado, whirlpool, swirling portal.

    ``strength`` tangential m/s^2 at ``core_radius`` (inside the core it
    ramps up linearly like a solid body, outside it decays 1/r like a
    real vortex -- no singularity at the axis).  ``inflow`` pulls toward
    the axis, ``lift`` pushes along it (tornado updraft).
    """
    center: tuple = (0.0, 0.0, 0.0)
    axis: tuple = (0.0, 0.0, 1.0)
    strength: float = 8.0
    core_radius: float = 1.0
    inflow: float = 0.0
    lift: float = 0.0
    radius: object = None
    falloff_power: float = 1.0

    def __post_init__(self):
        self.center = _vec(self.center, "center")
        self.axis = _unit(_vec(self.axis, "axis"), "axis")
        self.strength = _num(self.strength, "strength")
        self.core_radius = _num(self.core_radius, "core_radius", lo=1e-9)
        self.inflow = _num(self.inflow, "inflow")
        self.lift = _num(self.lift, "lift")
        self._init_falloff()

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0, charge=1.0):
        rel = _sub(_vec(position, "position"), self.center)
        along = _mul(self.axis, _dot(rel, self.axis))
        radial = _sub(rel, along)               # centre -> point, perp to axis
        r = _len(radial)
        fade = _falloff(_len(rel), self.radius, self.falloff_power)
        if fade == 0.0:
            return (0.0, 0.0, 0.0)
        if r < 1e-9:                            # on the axis: lift only
            return _mul(self.axis, self.lift * fade)
        radial_dir = _mul(radial, 1.0 / r)
        tangent = _cross(self.axis, radial_dir)
        profile = (r / self.core_radius if r < self.core_radius
                   else self.core_radius / r)
        accel = _add(_mul(tangent, self.strength * profile),
                     _mul(radial_dir, -self.inflow * profile))
        accel = _add(accel, _mul(self.axis, self.lift))
        return _mul(accel, fade)


@dataclass
class MagneticField(_Falloff):
    """Magnet: pole attractor/repulsor, or true Lorentz q*(v x B).

    mode="pole" (default, Blender-like): charged things are pulled to
    ``center`` with softened inverse-power falloff; negative ``strength``
    or negative charge repels.  ``softening`` caps the force near the
    pole so nothing explodes to infinity.
    mode="lorentz": uniform field ``b_field``; acceleration =
    charge * (velocity x B) / mass-ish -- perpendicular to motion, so it
    curves paths into circles without changing speed.
    """
    center: tuple = (0.0, 0.0, 0.0)
    strength: float = 20.0
    mode: str = "pole"
    b_field: tuple = (0.0, 0.0, 1.0)
    falloff: float = 2.0             # pole: force ~ 1/(d^2+soft^2)^(p/2)
    softening: float = 0.35
    radius: object = None
    falloff_power: float = 1.0

    def __post_init__(self):
        self.center = _vec(self.center, "center")
        self.b_field = _vec(self.b_field, "b_field")
        self.strength = _num(self.strength, "strength")
        if self.mode not in ("pole", "lorentz"):
            raise ValueError("mode must be 'pole' or 'lorentz'")
        self.falloff = _num(self.falloff, "falloff", lo=0)
        self.softening = _num(self.softening, "softening", lo=1e-9)
        self._init_falloff()

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0, charge=1.0):
        charge = _num(charge, "charge")
        if charge == 0.0 or self.strength == 0.0:
            return (0.0, 0.0, 0.0)
        p = _vec(position, "position")
        if self.mode == "lorentz":
            fade = _falloff(_len(_sub(p, self.center)), self.radius,
                            self.falloff_power)
            return _mul(_cross(_vec(velocity, "velocity"), self.b_field),
                        self.strength * charge * fade)
        delta = _sub(self.center, p)            # toward the pole
        d = _len(delta)
        if d < 1e-12:
            return (0.0, 0.0, 0.0)
        fade = _falloff(d, self.radius, self.falloff_power)
        magnitude = (self.strength * charge * fade
                     / (d * d + self.softening ** 2) ** (self.falloff / 2))
        return _mul(delta, magnitude / d)


@dataclass
class WindField(_Falloff):
    """Constant push with optional gusting (flags, rain slant, leaves)."""
    direction: tuple = (1.0, 0.0, 0.0)
    strength: float = 3.0
    gust: float = 0.0                # 0..1 fraction of strength, sine gusts
    gust_frequency: float = 0.5      # Hz
    center: tuple = (0.0, 0.0, 0.0)
    radius: object = None
    falloff_power: float = 1.0

    def __post_init__(self):
        self.direction = _unit(_vec(self.direction, "direction"), "direction")
        self.center = _vec(self.center, "center")
        self.strength = _num(self.strength, "strength")
        self.gust = _num(self.gust, "gust", 0, 1)
        self.gust_frequency = _num(self.gust_frequency, "gust_frequency", lo=0)
        self._init_falloff()

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0, charge=1.0):
        fade = _falloff(_len(_sub(_vec(position, "position"), self.center)),
                        self.radius, self.falloff_power)
        gusting = 1.0 + self.gust * math.sin(
            2 * math.pi * self.gust_frequency * time)
        return _mul(self.direction, self.strength * gusting * fade)


@dataclass
class AttractorField(_Falloff):
    """Plain gravity-well / repulsor point (charge-independent magnet)."""
    center: tuple = (0.0, 0.0, 0.0)
    strength: float = 15.0           # negative = repulsor / explosion push
    softening: float = 0.5
    radius: object = None
    falloff_power: float = 1.0

    def __post_init__(self):
        self.center = _vec(self.center, "center")
        self.strength = _num(self.strength, "strength")
        self.softening = _num(self.softening, "softening", lo=1e-9)
        self._init_falloff()

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0, charge=1.0):
        delta = _sub(self.center, _vec(position, "position"))
        d = _len(delta)
        if d < 1e-12:
            return (0.0, 0.0, 0.0)
        fade = _falloff(d, self.radius, self.falloff_power)
        return _mul(delta, self.strength * fade
                    / (d * (d * d + self.softening ** 2)))


@dataclass
class HarmonicField(_Falloff):
    """Blender "Harmonic": spring toward ``center`` (or toward a shell
    of ``rest_length`` around it), a = -strength*(d-rest) - damping*v.
    ``strength`` is 1/s^2, so oscillation period = 2*pi/sqrt(strength),
    independent of mass -- jelly, buoys, force-field "orbit traps"."""
    center: tuple = (0.0, 0.0, 0.0)
    strength: float = 4.0
    damping: float = 0.0
    rest_length: float = 0.0
    radius: object = None
    falloff_power: float = 1.0

    def __post_init__(self):
        self.center = _vec(self.center, "center")
        self.strength = _num(self.strength, "strength", lo=0)
        self.damping = _num(self.damping, "damping", lo=0)
        self.rest_length = _num(self.rest_length, "rest_length", lo=0)
        self._init_falloff()

    @property
    def period(self):
        """Seconds per oscillation (rest_length=0, undamped)."""
        return (2 * math.pi / math.sqrt(self.strength)
                if self.strength > 0 else math.inf)

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0,
                     charge=1.0):
        delta = _sub(_vec(position, "position"), self.center)
        d = _len(delta)
        fade = _falloff(d, self.radius, self.falloff_power)
        if fade == 0.0:
            return (0.0, 0.0, 0.0)
        if d < 1e-12:
            spring = (0.0, 0.0, 0.0)
        else:
            spring = _mul(delta, -self.strength * (d - self.rest_length) / d)
        damp = _mul(_vec(velocity, "velocity"), -self.damping)
        return _mul(_add(spring, damp), fade)


@dataclass
class ChargeField(_Falloff):
    """Blender "Charge": Coulomb field of a point charge.
    a = strength * charge / (d^2 + softening^2) away from ``center``
    (like charges repel, opposite attract; strength folds in the
    source charge and 1/mass).  Exact inverse-square when softening~0."""
    center: tuple = (0.0, 0.0, 0.0)
    strength: float = 10.0
    softening: float = 0.05
    radius: object = None
    falloff_power: float = 1.0

    def __post_init__(self):
        self.center = _vec(self.center, "center")
        self.strength = _num(self.strength, "strength")
        self.softening = _num(self.softening, "softening", lo=0)
        self._init_falloff()

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0,
                     charge=1.0):
        charge = _num(charge, "charge")
        delta = _sub(_vec(position, "position"), self.center)
        d = _len(delta)
        if d < 1e-12 or charge == 0.0 or self.strength == 0.0:
            return (0.0, 0.0, 0.0)
        fade = _falloff(d, self.radius, self.falloff_power)
        magnitude = (self.strength * charge * fade
                     / (d * d + self.softening ** 2))
        return _mul(delta, magnitude / d)


@dataclass
class DragField:
    """Blender "Drag": velocity-opposing air/water resistance,
    a = -(linear + quadratic*|v|) * v.  Pure linear drag decays speed
    exponentially, v(t) = v0 * exp(-linear*t).  ``center``/``radius``
    optionally localise it (a tank of water, a wind tunnel exit)."""
    linear: float = 0.5
    quadratic: float = 0.0
    center: tuple = (0.0, 0.0, 0.0)
    radius: object = None
    falloff_power: float = 1.0

    def __post_init__(self):
        self.linear = _num(self.linear, "linear", lo=0)
        self.quadratic = _num(self.quadratic, "quadratic", lo=0)
        self.center = _vec(self.center, "center")
        if self.radius is not None:
            self.radius = _num(self.radius, "radius", lo=1e-9)
        self.falloff_power = _num(self.falloff_power, "falloff_power",
                                  lo=1e-9)

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0,
                     charge=1.0):
        v = _vec(velocity, "velocity")
        speed = _len(v)
        if speed < 1e-12:
            return (0.0, 0.0, 0.0)
        fade = _falloff(_len(_sub(_vec(position, "position"), self.center)),
                        self.radius, self.falloff_power)
        return _mul(v, -(self.linear + self.quadratic * speed) * fade)


@dataclass
class LennardJonesField(_Falloff):
    """Blender "Lennard-Jones": repels inside ``equilibrium``, attracts
    outside it, zero exactly at equilibrium -- molecules, flocking
    spacing, bubbles that keep their distance.  Potential form
    a(d) = strength * ( (eq/d)^13 - (eq/d)^7 ) / eq  (outward +)."""
    center: tuple = (0.0, 0.0, 0.0)
    strength: float = 5.0
    equilibrium: float = 1.0
    max_accel: float = 200.0    # clamp: the 13th power explodes up close
    radius: object = None
    falloff_power: float = 1.0

    def __post_init__(self):
        self.center = _vec(self.center, "center")
        self.strength = _num(self.strength, "strength")
        self.equilibrium = _num(self.equilibrium, "equilibrium", lo=1e-9)
        self.max_accel = _num(self.max_accel, "max_accel", lo=1e-9)
        self._init_falloff()

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0,
                     charge=1.0):
        delta = _sub(_vec(position, "position"), self.center)
        d = _len(delta)
        if d < 1e-12:
            return (0.0, 0.0, 0.0)
        fade = _falloff(d, self.radius, self.falloff_power)
        ratio = self.equilibrium / max(d, 0.2 * self.equilibrium)
        magnitude = self.strength * fade * (ratio ** 13 - ratio ** 7) \
            / self.equilibrium
        magnitude = max(-self.max_accel, min(self.max_accel, magnitude))
        return _mul(delta, magnitude / d)


@dataclass
class CurveGuideField:
    """Blender "Curve Guide": pull toward a polyline path and flow
    along it (rivers, conveyor streams, magic trails).
    ``strength`` = pull accel per metre off-path, ``flow`` = target
    speed along the path (m/s; the along-path velocity error is
    corrected at rate ``flow_gain``/s).  ``radius`` limits influence;
    ``closed`` joins the last point back to the first."""
    points: tuple = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    strength: float = 6.0
    flow: float = 2.0
    flow_gain: float = 2.0
    damping: float = 0.0     # /s, kills off-path oscillation
    radius: object = None
    falloff_power: float = 1.0
    closed: bool = False

    def __post_init__(self):
        pts = tuple(_vec(pt, "points") for pt in self.points)
        if len(pts) < 2:
            raise ValueError("curve guide needs at least 2 points")
        self.points = pts
        self.strength = _num(self.strength, "strength", lo=0)
        self.flow = _num(self.flow, "flow")
        self.flow_gain = _num(self.flow_gain, "flow_gain", lo=0)
        self.damping = _num(self.damping, "damping", lo=0)
        if self.radius is not None:
            self.radius = _num(self.radius, "radius", lo=1e-9)
        self.falloff_power = _num(self.falloff_power, "falloff_power",
                                  lo=1e-9)
        self._segments = []
        pairs = list(zip(pts, pts[1:]))
        if self.closed:
            pairs.append((pts[-1], pts[0]))
        for a, b in pairs:
            ab = _sub(b, a)
            length = _len(ab)
            if length > 1e-12:
                self._segments.append((a, ab, length))

    @property
    def length(self):
        return sum(seg[2] for seg in self._segments)

    def nearest(self, position):
        """(closest point on path, tangent there, distance)."""
        p = _vec(position, "position")
        best = None
        for a, ab, length in self._segments:
            t = max(0.0, min(1.0, _dot(_sub(p, a), ab) / (length * length)))
            closest = _add(a, _mul(ab, t))
            dist = _len(_sub(p, closest))
            if best is None or dist < best[2]:
                best = (closest, _mul(ab, 1.0 / length), dist)
        return best

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0,
                     charge=1.0):
        closest, tangent, dist = self.nearest(position)
        fade = _falloff(dist, self.radius, self.falloff_power)
        if fade == 0.0:
            return (0.0, 0.0, 0.0)
        pull = _mul(_sub(closest, _vec(position, "position")),
                    self.strength)
        v = _vec(velocity, "velocity")
        along_error = self.flow - _dot(v, tangent)
        push = _mul(tangent, self.flow_gain * along_error)
        v_perp = _sub(v, _mul(tangent, _dot(v, tangent)))
        damp = _mul(v_perp, -self.damping)
        return _mul(_add(_add(pull, push), damp), fade)


@dataclass
class BoidField(_Falloff):
    """Steering toward ``target`` (Blender "Boid" seek): accelerate
    toward a desired velocity that slows inside ``slow_radius`` so
    arrivals settle instead of orbiting; ``max_accel`` caps the push.
    ``flee=True`` runs away from the target instead."""
    target: tuple = (0.0, 0.0, 0.0)
    max_speed: float = 3.0
    max_accel: float = 8.0
    slow_radius: float = 1.5
    flee: bool = False
    radius: object = None
    falloff_power: float = 1.0
    center: tuple = (0.0, 0.0, 0.0)   # falloff centre (default: target)

    def __post_init__(self):
        self.target = _vec(self.target, "target")
        self.center = self.target
        self.max_speed = _num(self.max_speed, "max_speed", lo=1e-9)
        self.max_accel = _num(self.max_accel, "max_accel", lo=1e-9)
        self.slow_radius = _num(self.slow_radius, "slow_radius", lo=1e-9)
        self._init_falloff()

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0,
                     charge=1.0):
        delta = _sub(self.target, _vec(position, "position"))
        d = _len(delta)
        fade = _falloff(d, self.radius, self.falloff_power)
        if fade == 0.0:
            return (0.0, 0.0, 0.0)
        if d < 1e-12:
            desired = (0.0, 0.0, 0.0)
        else:
            speed = self.max_speed * min(1.0, d / self.slow_radius)
            desired = _mul(delta, speed / d)
            if self.flee:
                desired = _mul(desired, -1.0)
        steer = _sub(desired, _vec(velocity, "velocity"))
        magnitude = _len(steer)
        if magnitude > self.max_accel:
            steer = _mul(steer, self.max_accel / magnitude)
        return _mul(steer, fade)


@dataclass
class WeightedField:
    """Effector weight + time envelope around any field (Blender
    effector weights / animated strength): scale by ``weight``, fade
    in over ``fade_in`` s after ``start``, out over ``fade_out`` s
    before ``end`` (None = forever).  Nests inside FieldStack."""
    field: object = None
    weight: float = 1.0
    start: float = 0.0
    end: object = None
    fade_in: float = 0.0
    fade_out: float = 0.0

    def __post_init__(self):
        if not hasattr(self.field, "acceleration"):
            raise ValueError("weighted() needs a field with acceleration()")
        self.weight = _num(self.weight, "weight")
        self.start = _num(self.start, "start")
        if self.end is not None:
            self.end = _num(self.end, "end")
            if self.end < self.start:
                raise ValueError("end must be >= start")
        self.fade_in = _num(self.fade_in, "fade_in", lo=0)
        self.fade_out = _num(self.fade_out, "fade_out", lo=0)

    def envelope(self, time):
        """0..1 strength multiplier at ``time`` (before weight)."""
        if time < self.start:
            return 0.0
        if self.end is not None and time > self.end:
            return 0.0
        scale = 1.0
        if self.fade_in > 0:
            scale = min(scale, (time - self.start) / self.fade_in)
        if self.end is not None and self.fade_out > 0:
            scale = min(scale, (self.end - time) / self.fade_out)
        return max(0.0, min(1.0, scale))

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0,
                     charge=1.0):
        scale = self.weight * self.envelope(time)
        if scale == 0.0:
            return (0.0, 0.0, 0.0)
        return _mul(self.field.acceleration(position, velocity, time,
                                            charge), scale)


# ---------------------------------------------------------------- presets
def turbulence(strength=5.0, size=2.0, seed=0, **kw):
    return TurbulenceField(strength=strength, size=size, seed=seed, **kw)


def vortex(center=(0, 0, 0), strength=8.0, **kw):
    return VortexField(center=center, strength=strength, **kw)


def magnet(center=(0, 0, 0), strength=20.0, **kw):
    return MagneticField(center=center, strength=strength, **kw)


def wind(direction=(1, 0, 0), strength=3.0, **kw):
    return WindField(direction=direction, strength=strength, **kw)


def attractor(center=(0, 0, 0), strength=15.0, **kw):
    return AttractorField(center=center, strength=strength, **kw)


def harmonic(center=(0, 0, 0), strength=4.0, **kw):
    return HarmonicField(center=center, strength=strength, **kw)


def charge(center=(0, 0, 0), strength=10.0, **kw):
    return ChargeField(center=center, strength=strength, **kw)


def drag(linear=0.5, quadratic=0.0, **kw):
    return DragField(linear=linear, quadratic=quadratic, **kw)


def lennard_jones(center=(0, 0, 0), strength=5.0, **kw):
    return LennardJonesField(center=center, strength=strength, **kw)


def curve_guide(points, **kw):
    return CurveGuideField(points=tuple(points), **kw)


def boid(target=(0, 0, 0), **kw):
    return BoidField(target=target, **kw)


def weighted(field, weight=1.0, **kw):
    return WeightedField(field=field, weight=weight, **kw)


def tornado(center=(0, 0, 0), strength=10.0, seed=0):
    """Vortex + turbulence + lift, ready for a smoke/dust emitter."""
    return [VortexField(center=center, strength=strength, core_radius=1.2,
                        inflow=strength * 0.25, lift=strength * 0.9,
                        radius=6.0),
            TurbulenceField(strength=strength * 0.35, size=1.6, center=center,
                            radius=6.0, seed=seed)]


# ---------------------------------------------------------------- applying
@dataclass
class FieldStack:
    """Several fields summed; itself a field (nesting works)."""
    fields: list = field(default_factory=list)

    def add(self, fld):
        self.fields.append(fld)
        return self

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0, charge=1.0):
        total = (0.0, 0.0, 0.0)
        for fld in self.fields:
            total = _add(total, fld.acceleration(position, velocity, time,
                                                 charge))
        return total


def _as_stack(fields):
    if fields is None:
        return FieldStack([])
    if hasattr(fields, "acceleration"):
        return fields
    return FieldStack(list(fields))


def apply_fields(target, fields, dt, time=None):
    """Add field acceleration*dt to every particle/body in ``target``.

    ``target`` is a physics.Emitter (its .particles), a physics.World
    (its .bodies), or any iterable of objects with .position/.velocity
    (optional .charge).  Returns how many objects were pushed.
    """
    dt = _num(dt, "dt", lo=1e-9)
    stack = _as_stack(fields)
    items = getattr(target, "particles", None)
    if items is None:
        items = getattr(target, "bodies", None)
    if items is None:
        items = list(target)
    if time is None:
        time = getattr(target, "time", 0.0)
    pushed = 0
    for item in items:
        accel = stack.acceleration(item.position, item.velocity, time,
                                   getattr(item, "charge", 1.0))
        if accel != (0.0, 0.0, 0.0):
            item.velocity = _add(item.velocity, _mul(accel, dt))
            if getattr(item, "sleeping", False):
                item.sleeping = False
            pushed += 1
    return pushed


def step_with_fields(target, fields, dt, **step_kw):
    """Apply fields for ``dt`` then step the emitter/world once.

    Returns the target's own step result (Collision list for a World,
    the emitter itself for an Emitter).
    """
    apply_fields(target, fields, dt)
    return target.step(dt, **step_kw)


def bake_with_fields(target, fields, duration=2.0, fps=24):
    """Step with fields and return per-frame snapshots (incl. frame 0).

    Emitter -> [{time, particles:[...]}], World -> [{time, bodies:{...}}]
    (same shapes as their own bake()).
    """
    duration = _num(duration, "duration", lo=0)
    fps = _num(fps, "fps", lo=1e-9)
    is_emitter = hasattr(target, "particles")
    def snap():
        if is_emitter:
            return {"time": target.time, "particles": target.snapshot()}
        return {"time": target.time,
                "bodies": {b.name: b.position for b in target.bodies},
                "rotations": {b.name: b.rotation for b in target.bodies}}
    frames = [snap()]
    for _ in range(round(duration * fps)):
        step_with_fields(target, fields, 1.0 / fps)
        frames.append(snap())
    return frames


def sample_field(fields, points, velocity=(0, 0, 0), time=0.0, charge=1.0):
    """Accelerations at many points (proof plots, debugging, AI checks)."""
    stack = _as_stack(fields)
    return [stack.acceleration(p, velocity, time, charge) for p in points]


# ================================================================ breadth
# Remaining Blender effector shapes/wrappers. Every field keeps the
# acceleration(position, velocity, time, charge) protocol, so they
# compose with FieldStack / step_with_fields unchanged.

@dataclass
class UniformField:
    """Constant acceleration everywhere (extra gravity, conveyor push)."""
    acceleration_vec: tuple = (0.0, 0.0, -9.81)

    def __post_init__(self):
        self.acceleration_vec = _vec(self.acceleration_vec, "acceleration")

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0,
                     charge=1.0):
        return self.acceleration_vec


@dataclass
class BuoyancyField(_Falloff):
    """Upward lift inside a region (underwater / hot-air rise):
    strength m/s^2 up, stronger below ``surface_z``."""
    center: tuple = (0.0, 0.0, 0.0)
    strength: float = 12.0
    surface_z: float = 0.0
    radius: object = None
    falloff_power: float = 1.0

    def __post_init__(self):
        self.center = _vec(self.center, "center")
        self.strength = _num(self.strength, "strength")
        self.surface_z = _num(self.surface_z, "surface_z")
        self._init_falloff()

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0,
                     charge=1.0):
        depth = self.surface_z - position[2]
        if depth <= 0:
            return (0.0, 0.0, 0.0)
        dist = _len(_sub(position, self.center))
        scale = _falloff(dist, self.radius, self.falloff_power)
        return (0.0, 0.0, self.strength * min(1.0, depth) * scale)


@dataclass
class RepelSphereField(_Falloff):
    """Push out of a sphere (force-field collider / shockwave core):
    acceleration grows toward the centre."""
    center: tuple = (0.0, 0.0, 0.0)
    radius: float = 1.0
    strength: float = 20.0
    falloff_power: float = 1.0

    def __post_init__(self):
        self.center = _vec(self.center, "center")
        self.radius = _num(self.radius, "radius", lo=1e-9)
        self.strength = _num(self.strength, "strength")
        self._init_falloff()

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0,
                     charge=1.0):
        delta = _sub(position, self.center)
        dist = _len(delta)
        if dist >= self.radius:
            return (0.0, 0.0, 0.0)
        direction = _mul(delta, 1.0 / dist) if dist > 1e-9 else (0, 0, 1)
        depth = 1.0 - dist / self.radius
        return _mul(direction, self.strength * depth ** self.falloff_power)


@dataclass
class PlaneAttractorField:
    """Pull toward a plane (gravity floor / magnet wall): acceleration
    along -normal proportional to signed distance, capped."""
    normal: tuple = (0.0, 0.0, 1.0)
    offset: float = 0.0
    strength: float = 4.0
    max_accel: float = 30.0

    def __post_init__(self):
        self.normal = _unit(_vec(self.normal, "normal"), "normal")
        self.offset = _num(self.offset, "offset")
        self.strength = _num(self.strength, "strength", lo=0)
        self.max_accel = _num(self.max_accel, "max_accel", lo=0)

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0,
                     charge=1.0):
        signed = _dot(position, self.normal) - self.offset
        pull = max(-self.max_accel,
                   min(self.max_accel, -self.strength * signed))
        return _mul(self.normal, pull)


@dataclass
class MaskedField:
    """Wrapper: inner field only inside a sphere (effector mask)."""
    inner: object = None
    center: tuple = (0.0, 0.0, 0.0)
    radius: float = 2.0
    invert: bool = False

    def __post_init__(self):
        if self.inner is None or not hasattr(self.inner, "acceleration"):
            raise ValueError("MaskedField needs an inner field")
        self.center = _vec(self.center, "center")
        self.radius = _num(self.radius, "radius", lo=1e-9)

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0,
                     charge=1.0):
        inside = _len(_sub(position, self.center)) <= self.radius
        if inside == bool(self.invert):
            return (0.0, 0.0, 0.0)
        return self.inner.acceleration(position, velocity, time, charge)


@dataclass
class PulsedField:
    """Wrapper: inner field gated by a square/sine pulse in time
    (heartbeat blast, strobe wind). duty = on-fraction of period."""
    inner: object = None
    period: float = 1.0
    duty: float = 0.5
    smooth: bool = False

    def __post_init__(self):
        if self.inner is None or not hasattr(self.inner, "acceleration"):
            raise ValueError("PulsedField needs an inner field")
        self.period = _num(self.period, "period", lo=1e-9)
        self.duty = _num(self.duty, "duty", lo=0, hi=1)

    def envelope(self, time):
        phase = (float(time) % self.period) / self.period
        if self.smooth:
            return max(0.0, math.sin(math.pi * phase / max(self.duty, 1e-9))) \
                if phase < self.duty else 0.0
        return 1.0 if phase < self.duty else 0.0

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0,
                     charge=1.0):
        scale = self.envelope(time)
        if not scale:
            return (0.0, 0.0, 0.0)
        return _mul(self.inner.acceleration(position, velocity, time,
                                            charge), scale)


@dataclass
class ClampedField:
    """Wrapper: cap acceleration magnitude (stability limiter)."""
    inner: object = None
    max_accel: float = 25.0

    def __post_init__(self):
        if self.inner is None or not hasattr(self.inner, "acceleration"):
            raise ValueError("ClampedField needs an inner field")
        self.max_accel = _num(self.max_accel, "max_accel", lo=0)

    def acceleration(self, position, velocity=(0, 0, 0), time=0.0,
                     charge=1.0):
        accel = self.inner.acceleration(position, velocity, time, charge)
        mag = _len(accel)
        if mag > self.max_accel and mag > 0:
            return _mul(accel, self.max_accel / mag)
        return accel


def uniform(acceleration=(0, 0, -9.81)):
    return UniformField(acceleration)


def buoyancy(center=(0, 0, 0), strength=12.0, **kw):
    return BuoyancyField(center, strength, **kw)


def repel_sphere(center=(0, 0, 0), radius=1.0, strength=20.0, **kw):
    return RepelSphereField(center, radius, strength, **kw)


def plane_attractor(normal=(0, 0, 1), offset=0.0, strength=4.0, **kw):
    return PlaneAttractorField(normal, offset, strength, **kw)


def masked(field, center=(0, 0, 0), radius=2.0, invert=False):
    return MaskedField(field, center, radius, invert)


def pulsed(field, period=1.0, duty=0.5, smooth=False):
    return PulsedField(field, period, duty, smooth)


def clamped(field, max_accel=25.0):
    return ClampedField(field, max_accel)


def scaled(field, factor):
    """Scale any field's strength (negative = invert)."""
    return WeightedField(field, weight=_num(factor, "factor"))


def field_stats(fields, points, velocity=(0, 0, 0), time=0.0):
    """{mean, max} acceleration magnitude over sample points."""
    samples = sample_field(fields, points, velocity, time)
    mags = [_len(s) for s in samples]
    if not mags:
        return {"mean": 0.0, "max": 0.0, "count": 0}
    return {"mean": sum(mags) / len(mags), "max": max(mags),
            "count": len(mags)}


def gravity_well(center=(0, 0, 2), strength=30.0, radius=6.0):
    """Preset: softened point gravity that captures orbiting debris."""
    return attractor(center=center, strength=strength, radius=radius)


__all__ += ["UniformField", "BuoyancyField", "RepelSphereField",
            "PlaneAttractorField", "MaskedField", "PulsedField",
            "ClampedField", "uniform", "buoyancy", "repel_sphere",
            "plane_attractor", "masked", "pulsed", "clamped", "scaled",
            "field_stats", "gravity_well"]
