"""Easy soft-body + hair dynamics for Ashen (Z-up, metres, seconds).

    from soft_hair import jelly_cube, soft_ball, hair_cap

    j = jelly_cube(size=1.2, at=(0, 0, 2.2))      # falls, squashes, jiggles
    frames = j.bake(duration=2, fps=24)
    mesh = j.to_ashen_mesh()

    h = hair_cap(guides=60, length=1.1, wind=(2.5, 0.8, 0))
    h.step(1 / 24, substeps=12)
    tubes = h.to_ashen_mesh(children_per_guide=4)  # tapered tube strands

Solver: XPBD distance constraints (same family as cloth.py) --
compliance alpha (0 = inextensible), alpha_tilde = alpha/dt_sub**2,
so stiffness is substep-independent. Soft bodies are volumetric
spring lattices (structural + shear + bend springs) with an XPBD
volume-preservation (pressure) constraint, Blender-style goal
stiffness (pull toward goal positions), ground/sphere collision
with friction, and plastic deformation (rest lengths creep past a
yield strain, so dents stay). Hair is pinned-root XPBD chains with
bend constraints, gravity/wind/damping, clumping toward guide
strands, groom guides, interpolated children, tapered tube mesh.

Deterministic (seeded). Stdlib only; core/numpy lazily via MeshData.
When the optional Rust core is present (rust_accel.py, ASHEN_RUST=0
disables it) SoftBody.step/Hair.step run the same XPBD solver in
Rust, bit-identical to the Python solver below.
Honest limits: lattice soft bodies only (cube/ball presets, no
arbitrary tet meshes); colliders static analytic ground/spheres,
no two-way rigid coupling, no CCD; hair-hair collision is clumping
only (no strand self-collision), children are interpolated shapes,
not independently simulated.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

__all__ = [
    "SoftBody", "SoftHairError", "jelly_cube", "soft_ball",
    "Hair", "hair_cap", "cheat_sheet",
]


def _rust():
    try:
        from . import rust_accel
    except ImportError:
        import rust_accel
    return rust_accel


class SoftHairError(ValueError):
    """A mistake with the fix written into the message."""


# ---------------------------------------------------------------- helpers
def _vec(value, name="vector"):
    try:
        x, y, z = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise SoftHairError(f"{name} must be three numbers, got {value!r}") from exc
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise SoftHairError(f"{name} must be finite, got {value!r}")
    return (x, y, z)


def _num(value, name, lo=None, hi=None):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise SoftHairError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(value):
        raise SoftHairError(f"{name} must be finite, got {value!r}")
    if lo is not None and value < lo:
        raise SoftHairError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise SoftHairError(f"{name} must be <= {hi}, got {value}")
    return value


def _count(value, name, lo):
    if isinstance(value, bool) or int(value) != value or int(value) < lo:
        raise SoftHairError(f"{name} must be a whole number >= {lo}, got {value!r}")
    return int(value)


def _add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])
def _len(a): return math.sqrt(_dot(a, a))


def _unit(a, name="direction"):
    n = _len(a)
    if n < 1e-12:
        raise SoftHairError(f"{name} must have nonzero length, got {a!r}")
    return _mul(a, 1.0 / n)


def _mesh_data(positions, faces, name):
    try:
        from .curves import MeshData
    except ImportError:
        from curves import MeshData
    return MeshData(tuple(positions), tuple(faces), name)


@dataclass
class _Spring:
    a: int
    b: int
    rest: float
    compliance: float = 0.0
    kind: str = "structural"
    _lambda: float = field(default=0.0, repr=False)


def _solve_springs(pos, inv_mass, springs, dt):
    """One XPBD Gauss-Seidel pass over distance springs."""
    for s in springs:
        wa, wb = inv_mass[s.a], inv_mass[s.b]
        w = wa + wb
        if w == 0.0:
            continue
        d = _sub(pos[s.b], pos[s.a])
        dist = _len(d)
        if dist < 1e-12:
            continue
        n = _mul(d, 1.0 / dist)
        c = dist - s.rest
        alpha_tilde = s.compliance / (dt * dt)
        dlambda = (-c - alpha_tilde * s._lambda) / (w + alpha_tilde)
        s._lambda += dlambda
        corr = _mul(n, dlambda)
        if wa:
            pos[s.a] = _sub(pos[s.a], _mul(corr, wa))
        if wb:
            pos[s.b] = _add(pos[s.b], _mul(corr, wb))


# ---------------------------------------------------------------- soft body
class SoftBody:
    """Volumetric XPBD spring lattice with volume/goal/plastic terms.

    Build via :func:`jelly_cube` / :func:`soft_ball`, or directly from
    ``positions`` + ``springs`` ((a, b) index pairs) + surface ``faces``.
    """

    def __init__(self, positions, springs, faces, name="soft-body",
                 compliance=4e-3, shear_compliance=None,
                 bend_compliance=None, damping=0.4, gravity=(0, 0, -9.81),
                 ground_z=0.0, friction=0.6, volume_stiffness=0.7,
                 goal_stiffness=0.0, plastic_yield=None, plastic_rate=0.5,
                 velocity=(0, 0, 0)):
        self.name = name
        self._rest_positions = [_vec(p, "position") for p in positions]
        if len(self._rest_positions) < 4:
            raise SoftHairError("soft body needs at least 4 particles")
        self.positions = list(self._rest_positions)
        self.velocities = [_vec(velocity, "velocity")] * len(self.positions)
        self.faces = [tuple(int(i) for i in f) for f in faces]
        for f in self.faces:
            if len(f) != 3 or any(not 0 <= i < len(self.positions) for i in f):
                raise SoftHairError(f"face {f!r} is not a valid triangle")
        comp = {"structural": _num(compliance, "compliance", lo=0.0),
                "shear": _num(compliance if shear_compliance is None
                              else shear_compliance, "shear_compliance", lo=0.0),
                "bend": _num(compliance * 8 if bend_compliance is None
                             else bend_compliance, "bend_compliance", lo=0.0)}
        self.springs = []
        for item in springs:
            a, b = int(item[0]), int(item[1])
            kind = item[2] if len(item) > 2 else "structural"
            if kind not in comp:
                raise SoftHairError(f"spring kind must be one of {sorted(comp)}, got {kind!r}")
            rest = _len(_sub(self.positions[b], self.positions[a]))
            if rest < 1e-9:
                raise SoftHairError(f"spring ({a}, {b}) has zero rest length")
            self.springs.append(_Spring(a, b, rest, comp[kind], kind))
        self._rest_lengths = [s.rest for s in self.springs]
        self.compliances = dict(comp)
        self.damping = _num(damping, "damping", lo=0.0)
        self.gravity = _vec(gravity, "gravity")
        self.ground_z = None if ground_z is None else _num(ground_z, "ground_z")
        self.friction = _num(friction, "friction", lo=0.0, hi=1.0)
        self.volume_stiffness = _num(volume_stiffness, "volume_stiffness",
                                      lo=0.0, hi=1.0)
        self.goal_stiffness = _num(goal_stiffness, "goal_stiffness",
                                    lo=0.0, hi=1.0)
        self.plastic_yield = (None if plastic_yield is None
                              else _num(plastic_yield, "plastic_yield", lo=0.0))
        self.plastic_rate = _num(plastic_rate, "plastic_rate", lo=0.0, hi=1.0)
        self.goal_positions = list(self._rest_positions)
        self.goal_weights = [1.0] * len(self.positions)
        self._pinned = set()
        self._spheres = []          # (center, radius)
        self.rest_volume = abs(self.volume())
        if self.rest_volume < 1e-12:
            raise SoftHairError("soft body surface encloses no volume; "
                                "faces must form a closed outward shell")
        self.time = 0.0

    # -- shape queries -------------------------------------------------
    @property
    def particle_count(self):
        return len(self.positions)

    def volume(self):
        """Signed enclosed volume (divergence theorem over faces)."""
        v = 0.0
        for a, b, c in self.faces:
            v += _dot(self.positions[a],
                      _cross(self.positions[b], self.positions[c])) / 6.0
        return v

    def centroid(self):
        n = len(self.positions)
        return tuple(sum(p[i] for p in self.positions) / n for i in range(3))

    def bounds(self):
        lo = tuple(min(p[i] for p in self.positions) for i in range(3))
        hi = tuple(max(p[i] for p in self.positions) for i in range(3))
        return lo, hi

    def strain(self):
        """(mean, max) |current-rest|/rest over springs."""
        vals = [abs(_len(_sub(self.positions[s.b], self.positions[s.a]))
                    - s.rest) / s.rest for s in self.springs]
        return (sum(vals) / len(vals), max(vals)) if vals else (0.0, 0.0)

    def kinetic_energy(self):
        return 0.5 * sum(_dot(v, v) for v in self.velocities)

    def stats(self):
        lo, hi = self.bounds()
        return {"name": self.name, "particles": self.particle_count,
                "springs": len(self.springs), "faces": len(self.faces),
                "volume": abs(self.volume()), "rest_volume": self.rest_volume,
                "centroid": self.centroid(), "bounds": (lo, hi),
                "height": hi[2] - lo[2], "time": self.time}

    # -- setup ---------------------------------------------------------
    def pin(self, *indices):
        for i in indices:
            if not 0 <= int(i) < self.particle_count:
                raise SoftHairError(f"pin index {i} out of range")
            self._pinned.add(int(i))
        return self

    @property
    def pinned(self):
        return sorted(self._pinned)

    def set_compliance(self, structural=None, shear=None, bend=None):
        """Change stiffness mid-simulation; takes effect next step.

        Compliance alpha (m/N): 0 = inextensible, 4e-3 jelly,
        2e-2 very soft.  Only the kinds passed change.  Works
        identically on the Rust and Python solvers.  Returns the
        full ``{kind: compliance}`` dict now in force.
        """
        updates = {}
        for kind, value in (("structural", structural),
                            ("shear", shear), ("bend", bend)):
            if value is not None:
                updates[kind] = _num(value, f"{kind}_compliance", lo=0.0)
        if not updates:
            raise SoftHairError(
                "set_compliance needs at least one of "
                "structural=/shear=/bend=")
        for spring in self.springs:
            if spring.kind in updates:
                spring.compliance = updates[spring.kind]
        self.compliances.update(updates)
        return dict(self.compliances)

    def set_goal(self, positions=None, weights=None, stiffness=None):
        """Blender-style goal: particles pulled toward goal positions."""
        if positions is not None:
            if len(positions) != self.particle_count:
                raise SoftHairError("goal positions must match particle count")
            self.goal_positions = [_vec(p, "goal position") for p in positions]
        if weights is not None:
            if len(weights) != self.particle_count:
                raise SoftHairError("goal weights must match particle count")
            self.goal_weights = [_num(w, "goal weight", lo=0.0, hi=1.0)
                                 for w in weights]
        if stiffness is not None:
            self.goal_stiffness = _num(stiffness, "goal_stiffness",
                                        lo=0.0, hi=1.0)
        return self

    def move_goal(self, offset):
        off = _vec(offset, "goal offset")
        self.goal_positions = [_add(p, off) for p in self.goal_positions]
        return self

    def add_sphere(self, center, radius):
        self._spheres.append((_vec(center, "sphere center"),
                              _num(radius, "sphere radius", lo=1e-9)))
        return self

    def reset(self):
        self._rust_cache = None
        self.positions = list(self._rest_positions)
        self.velocities = [(0.0, 0.0, 0.0)] * self.particle_count
        for s, rest in zip(self.springs, self._rest_lengths):
            s.rest = rest
        self.time = 0.0
        return self

    # -- simulation ----------------------------------------------------
    def _collide(self, pos, prev):
        hit = [False] * len(pos)
        for i, p in enumerate(pos):
            if i in self._pinned:
                continue
            x, y, z = p
            if self.ground_z is not None and z < self.ground_z:
                # friction: pull tangential position back toward prev
                x += (prev[i][0] - x) * self.friction
                y += (prev[i][1] - y) * self.friction
                z = self.ground_z
                hit[i] = True
            for center, radius in self._spheres:
                d = _sub((x, y, z), center)
                dist = _len(d)
                if dist < radius:
                    n = _mul(d, 1.0 / dist) if dist > 1e-12 else (0, 0, 1)
                    x, y, z = _add(center, _mul(n, radius))
                    hit[i] = True
            pos[i] = (x, y, z)
        return hit

    def _volume_pass(self, pos, inv_mass):
        """XPBD pressure: push surface along volume gradients."""
        if self.volume_stiffness <= 0:
            return
        grads = [(0.0, 0.0, 0.0)] * len(pos)
        vol = 0.0
        for a, b, c in self.faces:
            pa, pb, pc = pos[a], pos[b], pos[c]
            vol += _dot(pa, _cross(pb, pc)) / 6.0
            for i, g in ((a, _cross(pb, pc)), (b, _cross(pc, pa)),
                         (c, _cross(pa, pb))):
                grads[i] = _add(grads[i], _mul(g, 1.0 / 6.0))
        err = (abs(vol) - self.rest_volume)
        denom = sum(inv_mass[i] * _dot(grads[i], grads[i])
                    for i in range(len(pos)))
        if denom < 1e-18:
            return
        sign = 1.0 if vol >= 0 else -1.0
        scale = -sign * err / denom * self.volume_stiffness
        for i in range(len(pos)):
            if inv_mass[i]:
                pos[i] = _add(pos[i], _mul(grads[i], scale * inv_mass[i]))

    def step(self, dt=1 / 24, substeps=20, iterations=1):
        dt = _num(dt, "dt", lo=1e-9, hi=0.25)
        substeps = _count(substeps, "substeps", 1)
        iterations = _count(iterations, "iterations", 1)
        if _rust().soft_step(self, dt, substeps, iterations):
            self.time += dt
            return self
        h = dt / substeps
        inv_mass = [0.0 if i in self._pinned else 1.0
                    for i in range(self.particle_count)]
        damp = math.exp(-self.damping * h)
        for _ in range(substeps):
            prev = list(self.positions)
            for i in range(self.particle_count):
                if inv_mass[i] == 0.0:
                    self.velocities[i] = (0.0, 0.0, 0.0)
                    continue
                v = _mul(_add(self.velocities[i], _mul(self.gravity, h)), damp)
                self.velocities[i] = v
                self.positions[i] = _add(self.positions[i], _mul(v, h))
            for s in self.springs:
                s._lambda = 0.0
            for _ in range(iterations):
                _solve_springs(self.positions, inv_mass, self.springs, h)
                self._volume_pass(self.positions, inv_mass)
                if self.goal_stiffness > 0:
                    for i in range(self.particle_count):
                        w = self.goal_weights[i] * self.goal_stiffness
                        if w and inv_mass[i]:
                            self.positions[i] = _add(
                                self.positions[i],
                                _mul(_sub(self.goal_positions[i],
                                          self.positions[i]), w * 0.25))
                self._collide(self.positions, prev)
            for i in range(self.particle_count):
                if inv_mass[i]:
                    self.velocities[i] = _mul(
                        _sub(self.positions[i], prev[i]), 1.0 / h)
            self._plastic()
        self.time += dt
        return self

    def _plastic(self):
        """Rest lengths creep toward current past the yield strain."""
        if self.plastic_yield is None or self.plastic_rate <= 0:
            return
        for s in self.springs:
            dist = _len(_sub(self.positions[s.b], self.positions[s.a]))
            strain = (dist - s.rest) / s.rest
            if abs(strain) > self.plastic_yield:
                excess = dist - s.rest * (1 + math.copysign(
                    self.plastic_yield, strain))
                s.rest += excess * self.plastic_rate * 0.05

    def bake(self, duration=2.0, fps=24, substeps=20):
        """Simulate and return frames: time/positions/volume/centroid."""
        duration = _num(duration, "duration", lo=1e-9)
        fps = _count(fps, "fps", 1)
        frames = []
        steps = max(1, round(duration * fps))
        for k in range(steps + 1):
            lo, hi = self.bounds()
            frames.append({"time": k / fps,
                           "positions": list(self.positions),
                           "volume": abs(self.volume()),
                           "centroid": self.centroid(),
                           "height": hi[2] - lo[2]})
            if k < steps:
                self.step(1 / fps, substeps=substeps)
        return frames

    def mesh_data(self):
        return _mesh_data(self.positions, self.faces, self.name)

    def to_ashen_mesh(self):
        return self.mesh_data().to_ashen_mesh()


def jelly_cube(size=1.2, at=(0, 0, 2.0), resolution=4, **kw):
    """A wobbly cube: ``resolution``^3 lattice, dropped from ``at``."""
    size = _num(size, "size", lo=1e-6)
    at = _vec(at, "at")
    n = _count(resolution, "resolution", 2)
    pos, index = [], {}
    for k in range(n):
        for j in range(n):
            for i in range(n):
                index[(i, j, k)] = len(pos)
                pos.append((at[0] + (i / (n - 1) - 0.5) * size,
                            at[1] + (j / (n - 1) - 0.5) * size,
                            at[2] + (k / (n - 1) - 0.5) * size))
    springs = []
    for (i, j, k), a in index.items():
        for di, dj, dk, kind in (
                (1, 0, 0, "structural"), (0, 1, 0, "structural"),
                (0, 0, 1, "structural"),
                (1, 1, 0, "shear"), (1, -1, 0, "shear"),
                (1, 0, 1, "shear"), (1, 0, -1, "shear"),
                (0, 1, 1, "shear"), (0, 1, -1, "shear"),
                (2, 0, 0, "bend"), (0, 2, 0, "bend"), (0, 0, 2, "bend")):
            b = index.get((i + di, j + dj, k + dk))
            if b is not None:
                springs.append((a, b, kind))
    faces = []

    def quad(p, q, r, s):   # outward-wound quad -> 2 triangles
        faces.append((index[p], index[q], index[r]))
        faces.append((index[p], index[r], index[s]))

    m = n - 1
    for i in range(m):
        for j in range(m):
            quad((i, j, 0), (i, j + 1, 0), (i + 1, j + 1, 0), (i + 1, j, 0))
            quad((i, j, m), (i + 1, j, m), (i + 1, j + 1, m), (i, j + 1, m))
            quad((i, 0, j), (i + 1, 0, j), (i + 1, 0, j + 1), (i, 0, j + 1))
            quad((i, m, j), (i, m, j + 1), (i + 1, m, j + 1), (i + 1, m, j))
            quad((0, i, j), (0, i, j + 1), (0, i + 1, j + 1), (0, i + 1, j))
            quad((m, i, j), (m, i + 1, j), (m, i + 1, j + 1), (m, i, j + 1))
    kw.setdefault("name", "jelly-cube")
    return SoftBody(pos, springs, faces, **kw)


def soft_ball(radius=0.7, at=(0, 0, 2.0), rings=7, sectors=12, **kw):
    """A squishy ball: lat/long shell + centre particle + spokes."""
    radius = _num(radius, "radius", lo=1e-6)
    at = _vec(at, "at")
    rings = _count(rings, "rings", 3)
    sectors = _count(sectors, "sectors", 5)
    pos = [_add(at, (0, 0, radius))]                    # top pole
    for r in range(1, rings):
        phi = math.pi * r / rings
        for s in range(sectors):
            theta = 2 * math.pi * s / sectors
            pos.append(_add(at, (radius * math.sin(phi) * math.cos(theta),
                                 radius * math.sin(phi) * math.sin(theta),
                                 radius * math.cos(phi))))
    bottom = len(pos)
    pos.append(_add(at, (0, 0, -radius)))
    centre = len(pos)
    pos.append(at)

    def idx(r, s):
        return 1 + (r - 1) * sectors + (s % sectors)

    springs, faces = [], []
    for s in range(sectors):
        faces.append((0, idx(1, s + 1), idx(1, s)))
        faces.append((bottom, idx(rings - 1, s), idx(rings - 1, s + 1)))
        springs += [(0, idx(1, s), "structural"),
                    (bottom, idx(rings - 1, s), "structural")]
    for r in range(1, rings - 1):
        for s in range(sectors):
            faces.append((idx(r, s), idx(r, s + 1), idx(r + 1, s + 1)))
            faces.append((idx(r, s), idx(r + 1, s + 1), idx(r + 1, s)))
    for r in range(1, rings):
        for s in range(sectors):
            springs.append((idx(r, s), idx(r, s + 1), "structural"))
            springs.append((idx(r, s), centre, "bend"))
            if r < rings - 1:
                springs.append((idx(r, s), idx(r + 1, s), "structural"))
                springs.append((idx(r, s), idx(r + 1, s + 1), "shear"))
    springs += [(0, centre, "bend"), (bottom, centre, "bend")]
    kw.setdefault("name", "soft-ball")
    kw.setdefault("compliance", 6e-4)  # spokes: firmer than jelly
    return SoftBody(pos, springs, faces, **kw)


# ---------------------------------------------------------------- hair
class Hair:
    """Guide-strand hair: XPBD chains, clumping, interpolated children.

    Guides grow from a scalp sphere (``center``, ``radius``) or from
    explicit groom guides via :meth:`add_guide`. Roots are pinned to
    the scalp; :meth:`move_scalp` drags roots and strands lag behind.
    """

    def __init__(self, center=(0, 0, 1.6), radius=0.55, guides=60,
                 length=1.1, segments=8, seed=0, gravity=(0, 0, -9.81),
                 wind=(0, 0, 0), wind_strength=1.0, damping=1.2,
                 bend_compliance=2e-3, clump=0.35, droop=0.55,
                 name="hair"):
        self.name = name
        self.center = _vec(center, "center")
        self.radius = _num(radius, "radius", lo=1e-6)
        self.length = _num(length, "length", lo=1e-6)
        self.segments = _count(segments, "segments", 2)
        self.gravity = _vec(gravity, "gravity")
        self.wind = _vec(wind, "wind")
        self.wind_strength = _num(wind_strength, "wind_strength", lo=0.0)
        self.damping = _num(damping, "damping", lo=0.0)
        self.bend_compliance = _num(bend_compliance, "bend_compliance", lo=0.0)
        self.clump = _num(clump, "clump", lo=0.0, hi=1.0)
        self.droop = _num(droop, "droop", lo=0.0, hi=1.0)
        self._rng = random.Random(seed)
        self._guides = []       # dicts: root offset dir, points, prev, rest dir
        guides = _count(guides, "guides", 0)
        for _ in range(guides):
            # deterministic cap: upper hemisphere biased to the top
            theta = self._rng.uniform(0, 2 * math.pi)
            z = self._rng.uniform(0.05, 1.0) ** 0.7
            r = math.sqrt(max(0.0, 1 - z * z))
            normal = (r * math.cos(theta), r * math.sin(theta), z)
            self._add_guide_normal(normal,
                                   self.length * self._rng.uniform(0.8, 1.15))
        self.time = 0.0

    # -- guides / groom --------------------------------------------------
    def _add_guide_normal(self, normal, length):
        root = _add(self.center, _mul(normal, self.radius))
        direction = _unit(_add(_mul(normal, 1 - self.droop),
                               (0, 0, -self.droop)))
        seg = length / self.segments
        points = [_add(root, _mul(direction, seg * k))
                  for k in range(self.segments + 1)]
        self._guides.append({"normal": normal, "direction": direction,
                             "length": length, "points": points,
                             "prev": list(points),
                             "vel": [(0.0, 0.0, 0.0)] * len(points)})
        return len(self._guides) - 1

    def add_guide(self, root, direction, length=None):
        """Groom guide: explicit root + growth direction."""
        root = _vec(root, "guide root")
        direction = _unit(_vec(direction, "guide direction"), "guide direction")
        length = self.length if length is None else _num(length, "length", lo=1e-6)
        normal = _unit(_sub(root, self.center), "guide root offset") \
            if _len(_sub(root, self.center)) > 1e-9 else (0, 0, 1)
        seg = length / self.segments
        points = [_add(root, _mul(direction, seg * k))
                  for k in range(self.segments + 1)]
        self._guides.append({"normal": normal, "direction": direction,
                             "length": length, "points": points,
                             "prev": list(points),
                             "vel": [(0.0, 0.0, 0.0)] * len(points)})
        return len(self._guides) - 1

    @property
    def guide_count(self):
        return len(self._guides)

    def comb(self, direction, strength=0.6):
        """Groom: bend every guide's rest shape toward ``direction``."""
        direction = _unit(_vec(direction, "comb direction"), "comb direction")
        strength = _num(strength, "strength", lo=0.0, hi=1.0)
        for g in self._guides:
            root = g["points"][0]
            seg = g["length"] / self.segments
            for k in range(1, self.segments + 1):
                t = k / self.segments
                target = _add(root, _mul(direction, seg * k))
                g["points"][k] = _add(g["points"][k],
                                      _mul(_sub(target, g["points"][k]),
                                           strength * t))
            g["prev"] = list(g["points"])
        return self

    def move_scalp(self, center):
        """Move the scalp; roots follow, strand bodies lag (dynamics)."""
        center = _vec(center, "center")
        delta = _sub(center, self.center)
        self.center = center
        for g in self._guides:
            g["points"][0] = _add(g["points"][0], delta)
            g["prev"][0] = g["points"][0]
        return self

    # -- strands / children ----------------------------------------------
    def strands(self):
        """Guide strand curves: list of point lists, root first."""
        return [list(g["points"]) for g in self._guides]

    def children(self, per_guide=4, spread=0.09, seed=1):
        """Interpolated child strands around each guide (Blender children).

        Each child root is offset from its guide root; its shape blends
        the two nearest guides by root distance, keeping its offset.
        """
        per_guide = _count(per_guide, "per_guide", 0)
        spread = _num(spread, "spread", lo=0.0)
        rng = random.Random(seed)
        out = []
        roots = [g["points"][0] for g in self._guides]
        for gi, g in enumerate(self._guides):
            near = sorted(range(len(roots)),
                          key=lambda j: _len(_sub(roots[j], roots[gi])))[:2]
            for _ in range(per_guide):
                off = (rng.uniform(-spread, spread),
                       rng.uniform(-spread, spread),
                       rng.uniform(-spread, spread) * 0.4)
                child_root = _add(roots[gi], off)
                if len(near) == 2 and near[1] != gi:
                    d0 = _len(off) + 1e-6
                    d1 = _len(_sub(child_root, roots[near[1]])) + 1e-6
                    w = d0 / (d0 + d1)          # weight of neighbour guide
                else:
                    w = 0.0
                pts = []
                for k in range(self.segments + 1):
                    p = self._guides[gi]["points"][k]
                    if w:
                        q = self._guides[near[1]]["points"][k]
                        p = _add(_mul(p, 1 - w), _mul(q, w))
                    pts.append(_add(p, _mul(off, 1 - 0.5 * k / self.segments)))
                out.append(pts)
        return out

    def all_strands(self, children_per_guide=0, **kw):
        return self.strands() + self.children(children_per_guide, **kw)

    def tips(self):
        return [g["points"][-1] for g in self._guides]

    def stats(self):
        tips = self.tips()
        return {"name": self.name, "guides": self.guide_count,
                "segments": self.segments, "clump": self.clump,
                "mean_tip": tuple(sum(t[i] for t in tips) / len(tips)
                                  for i in range(3)) if tips else None,
                "time": self.time}

    # -- dynamics ----------------------------------------------------------
    def step(self, dt=1 / 24, substeps=12):
        dt = _num(dt, "dt", lo=1e-9, hi=0.25)
        substeps = _count(substeps, "substeps", 1)
        if _rust().hair_step(self, dt, substeps):
            self.time += dt
            return self
        h = dt / substeps
        damp = math.exp(-self.damping * h)
        accel = _add(self.gravity, _mul(self.wind, self.wind_strength))
        # clump neighbours by root distance (roots move together)
        neighbours = []
        if self.clump > 0 and self.guide_count > 2:
            roots = [g["points"][0] for g in self._guides]
            neighbours = [sorted(range(len(roots)),
                                 key=lambda j: _len(_sub(roots[j], roots[i])))[1:5]
                          for i in range(len(roots))]
        for _ in range(substeps):
            snapshot = [list(g["points"]) for g in self._guides]
            for gi, g in enumerate(self._guides):
                pts, prev, vel = g["points"], g["prev"], g["vel"]
                seg = g["length"] / self.segments
                for k in range(1, self.segments + 1):
                    vel[k] = _mul(_add(vel[k], _mul(accel, h)), damp)
                    prev[k] = pts[k]
                    pts[k] = _add(pts[k], _mul(vel[k], h))
                # XPBD segment + bend constraints, root pinned
                springs = [_Spring(k - 1, k, seg, 0.0)
                           for k in range(1, self.segments + 1)]
                springs += [_Spring(k - 2, k, 2 * seg, self.bend_compliance,
                                    "bend")
                            for k in range(2, self.segments + 1)]
                inv = [0.0] + [1.0] * self.segments
                for _ in range(2):
                    _solve_springs(pts, inv, springs, h)
                    pts[0] = snapshot[gi][0]
                    if neighbours:
                        near = neighbours[gi]
                        for k in range(2, self.segments + 1):
                            t = k / self.segments
                            centre = tuple(
                                sum(snapshot[j][k][i] for j in near)
                                / len(near) for i in range(3))
                            pts[k] = _add(pts[k], _mul(
                                _sub(centre, pts[k]),
                                self.clump * 0.0025 * t * t))
                    # scalp collision: keep points outside the sphere
                    for k in range(1, self.segments + 1):
                        d = _sub(pts[k], self.center)
                        dist = _len(d)
                        if dist < self.radius:
                            n = _mul(d, 1 / dist) if dist > 1e-12 else (0, 0, 1)
                            pts[k] = _add(self.center, _mul(n, self.radius))
                for k in range(1, self.segments + 1):
                    vel[k] = _mul(_sub(pts[k], prev[k]), 1.0 / h)
        self.time += dt
        return self

    def bake(self, duration=2.0, fps=24, substeps=12):
        duration = _num(duration, "duration", lo=1e-9)
        fps = _count(fps, "fps", 1)
        frames, steps = [], max(1, round(duration * fps))
        for k in range(steps + 1):
            frames.append({"time": k / fps, "strands": self.strands(),
                           "mean_tip": self.stats()["mean_tip"]})
            if k < steps:
                self.step(1 / fps, substeps=substeps)
        return frames

    # -- render tubes ------------------------------------------------------
    def tube_mesh(self, radius=0.016, sides=5, taper=0.25,
                  children_per_guide=0, **child_kw):
        """Merged tapered tube mesh for guides (+ interpolated children)."""
        radius = _num(radius, "radius", lo=1e-9)
        sides = _count(sides, "sides", 3)
        taper = _num(taper, "taper", lo=0.0, hi=1.0)
        positions, faces = [], []
        for strand in self.all_strands(children_per_guide, **child_kw):
            base = len(positions)
            rings = []
            for k, p in enumerate(strand):
                if k == 0:
                    tangent = _unit(_sub(strand[1], strand[0]))
                elif k == len(strand) - 1:
                    tangent = _unit(_sub(strand[-1], strand[-2]))
                else:
                    tangent = _unit(_sub(strand[k + 1], strand[k - 1]))
                ref = (0, 0, 1) if abs(tangent[2]) < 0.9 else (1, 0, 0)
                side = _unit(_cross(tangent, ref))
                up = _cross(side, tangent)
                r = radius * (1 - (1 - taper) * k / (len(strand) - 1))
                ring = []
                for s in range(sides):
                    a = 2 * math.pi * s / sides
                    off = _add(_mul(side, math.cos(a) * r),
                               _mul(up, math.sin(a) * r))
                    ring.append(len(positions))
                    positions.append(_add(p, off))
                rings.append(ring)
            for k in range(len(rings) - 1):
                for s in range(sides):
                    a, b = rings[k][s], rings[k][(s + 1) % sides]
                    c, d = rings[k + 1][(s + 1) % sides], rings[k + 1][s]
                    faces += [(a, b, c), (a, c, d)]
            tip = len(positions)
            positions.append(strand[-1])
            for s in range(sides):
                faces.append((rings[-1][s], rings[-1][(s + 1) % sides], tip))
            _ = base
        return _mesh_data(positions, faces, self.name + "-tubes")

    def to_ashen_mesh(self, **kw):
        return self.tube_mesh(**kw).to_ashen_mesh()


def hair_cap(center=(0, 0, 1.6), radius=0.55, guides=60, length=1.1,
             wind=(0, 0, 0), **kw):
    """Hair on a scalp sphere -- add a head sphere under it to render."""
    return Hair(center=center, radius=radius, guides=guides,
                length=length, wind=wind, **kw)


def cheat_sheet():
    return (
        "ashen_easy soft_hair cheat sheet (XPBD, Z-up, metres)\n"
        "  jelly_cube(size, at, resolution=4)  soft_ball(radius, at)\n"
        "  .step(dt, substeps=20) .bake(duration, fps) .reset() .pin(i,...)\n"
        "  compliance: 0 rigid, 4e-3 jelly, 2e-2 very soft (substep-free)\n"
        "  volume_stiffness 0..1 pressure; goal_stiffness + .set_goal/\n"
        "  .move_goal; plastic_yield=strain + plastic_rate = dents stay\n"
        "  .add_sphere(center, r) collider; ground_z=None floats\n"
        "  hair_cap(center, radius, guides, length, wind=(x,y,z), clump=0..1)\n"
        "  .step/.bake .comb(dir) .move_scalp(c) .add_guide(root, dir)\n"
        "  .strands() curves .children(per_guide) interpolated\n"
        "  .tube_mesh(radius, sides, children_per_guide) .to_ashen_mesh()"
    )


# ================================================================ breadth
# Blender soft-body / hair sub-features on public state. Hot XPBD
# soft/hair steps already run in the Rust core when present.

SOFT_MATERIALS = {
    # compliance alpha m/N, damping, volume stiffness, goal stiffness
    "jelly": {"compliance": 4e-3, "damping": 0.4,
              "volume_stiffness": 0.7, "goal_stiffness": 0.0},
    "rubber": {"compliance": 6e-4, "damping": 0.8,
               "volume_stiffness": 0.9, "goal_stiffness": 0.15},
    "foam": {"compliance": 1.2e-2, "damping": 1.6,
             "volume_stiffness": 0.35, "goal_stiffness": 0.0},
    "clay": {"compliance": 2e-3, "damping": 2.2,
             "volume_stiffness": 0.8, "goal_stiffness": 0.0,
             "plastic_yield": 0.08, "plastic_rate": 0.7},
    "balloon": {"compliance": 3e-3, "damping": 0.25,
                "volume_stiffness": 1.0, "goal_stiffness": 0.0},
}


def soft_material(name):
    """Preset kwargs: jelly_cube(**soft_material('rubber'))."""
    if name not in SOFT_MATERIALS:
        raise SoftHairError(f"material must be one of "
                            f"{sorted(SOFT_MATERIALS)}, got {name!r}")
    return dict(SOFT_MATERIALS[name])


def volume_ratio(body):
    """Current/rest volume (1.0 = undeformed; <1 squashed)."""
    return abs(body.volume()) / body.rest_volume


def squash(body, axis=2, amount=0.25, center=None):
    """Instant squash-and-stretch deformation about the centroid:
    scale ``axis`` by 1-amount, other axes by 1+amount/2 (volume-ish
    preserving cartoon squash). Returns the axis scale."""
    amount = _num(amount, "amount", lo=-0.9, hi=0.9)
    if axis not in (0, 1, 2):
        raise SoftHairError(f"axis must be 0|1|2, got {axis!r}")
    pivot = body.centroid() if center is None else _vec(center, "center")
    scales = [1.0 + amount / 2.0] * 3
    scales[axis] = 1.0 - amount
    body.positions = [
        tuple(pivot[i] + (p[i] - pivot[i]) * scales[i] for i in range(3))
        for p in body.positions]
    return scales[axis]


def poke(body, point, radius=0.4, depth=0.2, direction=(0, 0, -1)):
    """Dent: push particles within ``radius`` of ``point`` along
    ``direction`` with smooth falloff. Returns particles moved."""
    point = _vec(point, "point")
    direction = _unit(_vec(direction, "direction"), "direction")
    radius = _num(radius, "radius", lo=1e-9)
    depth = _num(depth, "depth", lo=0)
    moved = 0
    for i, pos in enumerate(body.positions):
        if i in body._pinned:
            continue
        dist = _len(_sub(pos, point))
        if dist <= radius:
            falloff = 0.5 * (1 + math.cos(math.pi * dist / radius))
            body.positions[i] = _add(pos, _mul(direction, depth * falloff))
            moved += 1
    return moved


def soft_impulse(body, impulse, point=None, radius=None):
    """Velocity kick, optionally localised around ``point``."""
    impulse = _vec(impulse, "impulse")
    moved = 0
    for i, pos in enumerate(body.positions):
        if i in body._pinned:
            continue
        weight = 1.0
        if point is not None and radius:
            dist = _len(_sub(pos, _vec(point, "point")))
            if dist > radius:
                continue
            weight = 1.0 - dist / radius
        body.velocities[i] = _add(body.velocities[i], _mul(impulse, weight))
        moved += 1
    return moved


def strand_lengths(hair):
    """Per-guide current strand length (sum of segment lengths)."""
    lengths = []
    for guide in hair._guides:
        pts = guide["points"]
        lengths.append(sum(_len(_sub(pts[k + 1], pts[k]))
                           for k in range(len(pts) - 1)))
    return lengths


def cut_hair(hair, keep_fraction=0.6):
    """Shorten every guide to ``keep_fraction`` of its length
    (haircut): points rescaled from the root, rest length updated.
    Returns mean new length."""
    keep = _num(keep_fraction, "keep_fraction", lo=0.05, hi=1.0)
    for guide in hair._guides:
        root = guide["points"][0]
        guide["points"] = [_add(root, _mul(_sub(p, root), keep))
                           for p in guide["points"]]
        guide["prev"] = list(guide["points"])
        guide["length"] *= keep
    lengths = strand_lengths(hair)
    return sum(lengths) / len(lengths) if lengths else 0.0


def curl_hair(hair, curl=0.5, wavelength=0.35):
    """Groom curls: sinusoidal offset growing toward the tip,
    perpendicular to each guide's growth direction."""
    curl = _num(curl, "curl", lo=0, hi=1)
    wavelength = _num(wavelength, "wavelength", lo=1e-9)
    for guide in hair._guides:
        direction = guide["direction"]
        helper = (0, 0, 1) if abs(direction[2]) < 0.9 else (1, 0, 0)
        side = _unit(_cross(direction, helper), "curl side")
        seg = guide["length"] / hair.segments
        for k in range(1, hair.segments + 1):
            t = k / hair.segments
            offset = curl * 0.12 * t * math.sin(
                2 * math.pi * seg * k / wavelength)
            guide["points"][k] = _add(guide["points"][k],
                                      _mul(side, offset))
        guide["prev"] = list(guide["points"])
    return hair


def frizz_hair(hair, amount=0.05, seed=3):
    """Deterministic frizz: jitter non-root points (flyaways)."""
    amount = _num(amount, "amount", lo=0)
    rng = random.Random(seed)
    for guide in hair._guides:
        for k in range(1, hair.segments + 1):
            t = k / hair.segments
            jitter = tuple(rng.uniform(-amount, amount) * t
                           for _ in range(3))
            guide["points"][k] = _add(guide["points"][k], jitter)
        guide["prev"] = list(guide["points"])
    return hair


def wet_hair(hair, wetness=0.7):
    """Wet hair: clumps hard, droops, heavier damping. Returns the
    (clump, droop, damping) now in force."""
    wetness = _num(wetness, "wetness", lo=0, hi=1)
    hair.clump = min(1.0, hair.clump + 0.55 * wetness)
    hair.droop = min(1.0, hair.droop + 0.35 * wetness)
    hair.damping += 1.2 * wetness
    return hair.clump, hair.droop, hair.damping


def mohawk(center=(0, 0, 1.6), radius=0.55, guides=40, length=0.7, **kw):
    """Mohawk groom: guides only along the centre strip, standing up."""
    hair = Hair(center=center, radius=radius, guides=0, length=length,
                droop=0.05, **kw)
    rng = random.Random(11)
    for i in range(int(guides)):
        t = i / max(1, guides - 1) - 0.5
        root = (center[0] + rng.uniform(-0.03, 0.03),
                center[1] + t * radius * 1.5,
                center[2] + radius * math.sqrt(max(0.05, 1 - (t * 1.5) ** 2)))
        hair.add_guide(root, (0, t * 0.6, 1), length=length)
    return hair


def ponytail(center=(0, 0, 1.6), radius=0.55, guides=50, length=1.3, **kw):
    """Ponytail groom: guides gathered at the back of the scalp,
    flowing down-back."""
    hair = Hair(center=center, radius=radius, guides=0, length=length,
                droop=0.85, clump=0.7, **kw)
    rng = random.Random(7)
    anchor = (center[0], center[1] - radius * 0.85, center[2] + radius * 0.45)
    for _ in range(int(guides)):
        root = tuple(anchor[i] + rng.uniform(-0.07, 0.07) for i in range(3))
        hair.add_guide(root, (rng.uniform(-0.15, 0.15), -0.55, -0.8),
                       length=length * rng.uniform(0.85, 1.1))
    return hair


def hair_colours(hair, root_colour=(0.16, 0.09, 0.05),
                 tip_colour=(0.55, 0.38, 0.22)):
    """Per-guide (root, tip) colour gradient pairs for tube shading."""
    root = tuple(_num(c, "colour", lo=0, hi=1) for c in root_colour)
    tip = tuple(_num(c, "colour", lo=0, hi=1) for c in tip_colour)
    return [(root, tip)] * hair.guide_count


def scalp_collide(hair, center=None, radius=None, margin=0.01):
    """Push strand points out of the scalp sphere (hair/head
    collision). Returns points pushed."""
    center = hair.center if center is None else _vec(center, "center")
    radius = hair.radius if radius is None else _num(radius, "radius", lo=0)
    limit = radius + _num(margin, "margin", lo=0)
    pushed = 0
    for guide in hair._guides:
        for k in range(1, len(guide["points"])):
            delta = _sub(guide["points"][k], center)
            dist = _len(delta)
            if 1e-9 < dist < limit:
                guide["points"][k] = _add(center, _mul(delta, limit / dist))
                pushed += 1
    return pushed


__all__ += ["SOFT_MATERIALS", "soft_material", "volume_ratio", "squash",
            "poke", "soft_impulse", "strand_lengths", "cut_hair",
            "curl_hair", "frizz_hair", "wet_hair", "mohawk", "ponytail",
            "hair_colours", "scalp_collide"]
