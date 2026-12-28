"""Easy XPBD cloth for Ashen (Z-up): flag, curtain, drape, tablecloth.

For an AI (or human) directing a shot, not a Blender replacement::

    from cloth import flag, curtain, drape, Cloth

    f = flag(width=2.4, height=1.4, at=(0, 0, 2.2), wind=(3, 1.2, 0))
    pillow = Cloth(..., pressure=30)   # Pa along face normals: inflates
    frames = f.bake(duration=2, fps=24)        # [{time, positions, ...}]
    f.bake_to_cache('cache/', duration=2)      # disk point cache + manifest
    mesh = f.mesh_data()                       # vertices/faces, double-sided
    scene.add(f.to_ashen_mesh(), material, (0, 0, 0))

    d = drape(size=2.6, at=(0, 0, 2.0))        # falls...
    d.add_sphere((0, 0, 0.8), radius=0.8)      # ...and settles over this
    d.step(1 / 24, substeps=20)

Solver: real XPBD (Macklin et al.) -- distance constraints with
compliance ``alpha`` (0 = inextensible, larger = stretchier, in
m/N), ``alpha_tilde = alpha / dt_sub**2``, Lagrange multipliers
accumulated per substep, so stiffness does NOT change when you
change substeps/iterations (that is the whole point of XPBD vs PBD).
Structural + shear + bend constraint sets, small-step substepping,
per-triangle aerodynamic wind, ground/sphere/box/plane colliders with
friction, optional tearing and optional self-collision.

Deterministic: no randomness at all; same inputs => identical output.
Stdlib only (numpy/core only lazily in ``to_ashen_mesh``); when the
optional Rust core is present (rust_accel.py, ASHEN_RUST=0 disables
it) Cloth.step runs the same XPBD solver in Rust.

Honest limits: rectangular grids only (no arbitrary garment meshes,
sewing, or patterns); bend is distance-based skip-one constraints,
not a dihedral bending model, so folds are soft/rounded; colliders
are static analytic shapes (no moving/animated colliders, no cloth
vs rigid-body two-way coupling -- cloth does not push physics.World
bodies); no continuous collision detection (a fast cloth can tunnel
through a thin collider -- raise substeps); self-collision is a
simple thickness push-apart, not a robust contact solver, and is
off by default; tearing removes constraints but does not split the
render mesh topology (torn faces still draw, stretched).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from dataclasses import dataclass, field

__all__ = [
    "Cloth", "ClothError", "Constraint", "flag", "curtain", "drape",
    "cheat_sheet",
]

Vec = tuple  # (x, y, z) floats, Z up, metres / seconds


def _rust():
    try:
        from . import rust_accel
    except ImportError:
        import rust_accel
    return rust_accel


class ClothError(ValueError):
    """A mistake with the fix written into the message."""


# ---------------------------------------------------------------- helpers
def _vec(value, name="vector"):
    try:
        x, y, z = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ClothError(f"{name} must be three numbers, got {value!r}") from exc
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ClothError(f"{name} must be finite, got {value!r}")
    return (x, y, z)


def _num(value, name, lo=None, hi=None):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ClothError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(value):
        raise ClothError(f"{name} must be finite, got {value!r}")
    if lo is not None and value < lo:
        raise ClothError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise ClothError(f"{name} must be <= {hi}, got {value}")
    return value


def _count(value, name, lo):
    if isinstance(value, bool) or int(value) != value or int(value) < lo:
        raise ClothError(f"{name} must be a whole number >= {lo}, got {value!r}")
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
        raise ClothError(f"{name} must have nonzero length, got {a!r}")
    return _mul(a, 1.0 / n)


# ---------------------------------------------------------------- constraint
@dataclass
class Constraint:
    """One XPBD distance constraint between particles ``a`` and ``b``."""
    a: int
    b: int
    rest: float
    compliance: float = 0.0     # alpha, m/N; 0 = inextensible
    kind: str = "structural"    # structural | shear | bend
    alive: bool = True
    _lambda: float = field(default=0.0, repr=False)


# ---------------------------------------------------------------- cloth
class Cloth:
    """A rectangular XPBD cloth grid.

    ``cols`` x ``rows`` particles spanning ``width`` x ``height``
    metres, centred at ``at``, lying in the plane spanned by unit
    axes ``u`` (across, width) and ``v`` (along, height).
    ``orientation="vertical"`` (default) hangs in the XZ plane facing
    +Y with row 0 at the top; ``"horizontal"`` lies in the XY plane
    (drape/tablecloth) with row 0 at -Y.  Or pass explicit ``u``/``v``.

    Compliance (stretchiness, m/N): ``structural_compliance`` for
    edge springs, ``shear_compliance`` for diagonals,
    ``bend_compliance`` for skip-one (fold stiffness).  0 is rigid;
    try 1e-5 (firm fabric) .. 1e-2 (rubbery).  ``mass`` is total kg.
    """

    def __init__(self, width=2.0, height=1.4, cols=17, rows=13,
                 at=(0, 0, 2.0), orientation="vertical", u=None, v=None,
                 mass=0.4, gravity=(0, 0, -9.81), wind=(0, 0, 0),
                 wind_strength=1.0, damping=0.08,
                 structural_compliance=0.0, shear_compliance=1e-5,
                 bend_compliance=2e-3, thickness=0.01, friction=0.5,
                 ground_z=0.0, tear_strain=None, self_collision=False, ripple=0.0,
                 pressure=0.0, name="cloth"):
        self.width = _num(width, "width", lo=1e-6)
        self.height = _num(height, "height", lo=1e-6)
        self.cols = _count(cols, "cols", 2)
        self.rows = _count(rows, "rows", 2)
        self.name = str(name)
        center = _vec(at, "at")
        if u is None and v is None:
            if orientation == "vertical":
                u, v = (1, 0, 0), (0, 0, -1)     # row 0 = top edge
            elif orientation == "horizontal":
                u, v = (1, 0, 0), (0, 1, 0)      # row 0 = -Y edge
            else:
                raise ClothError(
                    f"orientation must be 'vertical' or 'horizontal', got "
                    f"{orientation!r}; or pass explicit u=/v= axes")
        elif u is None or v is None:
            raise ClothError("pass both u= and v= axes, or neither")
        self.u = _unit(_vec(u, "u"), "u")
        self.v = _unit(_vec(v, "v"), "v")
        if abs(_dot(self.u, self.v)) > 1e-6:
            raise ClothError(f"u and v must be perpendicular, got u={self.u} "
                             f"v={self.v}")
        self.mass = _num(mass, "mass", lo=1e-9)
        self.gravity = _vec(gravity, "gravity")
        self.wind = _vec(wind, "wind")
        self.wind_strength = _num(wind_strength, "wind_strength", lo=0)
        self.damping = _num(damping, "damping", lo=0)
        self.thickness = _num(thickness, "thickness", lo=0)
        self.friction = _num(friction, "friction", 0, 1)
        self.ground_z = None if ground_z is None else _num(ground_z, "ground_z")
        self.tear_strain = (None if tear_strain is None
                            else _num(tear_strain, "tear_strain", lo=0.01))
        self.self_collision = bool(self_collision)
        self.ripple = _num(ripple, "ripple", lo=0)
        # Blender-style cloth pressure: force = pressure * triangle area
        # along the face normal (u x v side).  Positive inflates/bulges
        # toward the normal, negative sucks inward.  Pascals-ish: try
        # 5 (gentle pillow) .. 100 (stiff balloon) on light fabric.
        self.pressure = _num(pressure, "pressure")
        compliances = {
            "structural": _num(structural_compliance,
                               "structural_compliance", lo=0),
            "shear": _num(shear_compliance, "shear_compliance", lo=0),
            "bend": _num(bend_compliance, "bend_compliance", lo=0),
        }
        self.compliances = dict(compliances)

        # Particle layout: index = row * cols + col.
        self.positions: list[Vec] = []
        for r in range(self.rows):
            for c in range(self.cols):
                fu = c / (self.cols - 1) - 0.5
                fv = r / (self.rows - 1) - 0.5
                p = _add(center, _add(_mul(self.u, fu * self.width),
                                      _mul(self.v, fv * self.height)))
                if self.ripple:
                    # Deterministic symmetry-breaker: a perfectly flat,
                    # perfectly symmetric cloth never buckles/folds.
                    normal = _cross(self.u, self.v)
                    wave = math.sin(fu * 9.0 + fv * 5.0) \
                        * math.sin(fv * 7.0 - fu * 3.0)
                    p = _add(p, _mul(normal, self.ripple * wave))
                self.positions.append(p)
        self._initial = list(self.positions)
        self.velocities: list[Vec] = [(0.0, 0.0, 0.0)] * len(self.positions)
        particle_mass = self.mass / len(self.positions)
        self._inv_mass = [1.0 / particle_mass] * len(self.positions)
        self._pinned: set[int] = set()
        self._w = list(self._inv_mass)  # inv mass, 0 where pinned
        self.time = 0.0
        self.torn = 0

        # Faces (two triangles per cell), wound so the normal faces
        # u x v (e.g. +Y for a vertical cloth, +Z for horizontal).
        self.faces: list[tuple] = []
        for r in range(self.rows - 1):
            for c in range(self.cols - 1):
                a, b = self.index(c, r), self.index(c + 1, r)
                d, e = self.index(c, r + 1), self.index(c + 1, r + 1)
                self.faces.append((a, b, d))
                self.faces.append((b, e, d))

        # Constraints: structural (right/down), shear (diagonals),
        # bend (skip-one right/down).
        self.constraints: list[Constraint] = []
        def link(a, b, kind):
            rest = _len(_sub(self.positions[a], self.positions[b]))
            self.constraints.append(
                Constraint(a, b, rest, compliances[kind], kind))
        for r in range(self.rows):
            for c in range(self.cols):
                i = self.index(c, r)
                if c + 1 < self.cols:
                    link(i, self.index(c + 1, r), "structural")
                if r + 1 < self.rows:
                    link(i, self.index(c, r + 1), "structural")
                if c + 1 < self.cols and r + 1 < self.rows:
                    link(i, self.index(c + 1, r + 1), "shear")
                    link(self.index(c + 1, r), self.index(c, r + 1), "shear")
                if c + 2 < self.cols:
                    link(i, self.index(c + 2, r), "bend")
                if r + 2 < self.rows:
                    link(i, self.index(c, r + 2), "bend")

        self._colliders: list[tuple] = []   # ("sphere",c,r) ("box",c,half) ("plane",n,off)

    # -- indexing / pinning ------------------------------------------------
    def index(self, col, row):
        if not (0 <= col < self.cols and 0 <= row < self.rows):
            raise ClothError(f"col/row ({col},{row}) outside "
                             f"{self.cols}x{self.rows} grid")
        return row * self.cols + col

    @property
    def particle_count(self):
        return len(self.positions)

    @property
    def pinned(self):
        return sorted(self._pinned)

    def pin(self, *indices):
        """Pin particles by index (they never move). Chainable."""
        for i in indices:
            i = int(i)
            if not 0 <= i < len(self.positions):
                raise ClothError(f"pin index {i} outside "
                                 f"0..{len(self.positions) - 1}")
            self._pinned.add(i)
            self._w[i] = 0.0
            self.velocities[i] = (0.0, 0.0, 0.0)
        return self

    def unpin(self, *indices):
        for i in indices:
            i = int(i)
            self._pinned.discard(i)
            self._w[i] = self._inv_mass[i]
        return self

    def pin_edge(self, edge="top"):
        """Pin a whole edge: top|bottom|left|right (grid edges; for a
        vertical cloth top = row 0, the hanging edge)."""
        if edge == "top":
            idx = [self.index(c, 0) for c in range(self.cols)]
        elif edge == "bottom":
            idx = [self.index(c, self.rows - 1) for c in range(self.cols)]
        elif edge == "left":
            idx = [self.index(0, r) for r in range(self.rows)]
        elif edge == "right":
            idx = [self.index(self.cols - 1, r) for r in range(self.rows)]
        else:
            raise ClothError(f"edge must be top|bottom|left|right, got {edge!r}")
        return self.pin(*idx)

    def pin_corners(self, which="top"):
        """Pin two corners: top|bottom|all."""
        tl, tr = self.index(0, 0), self.index(self.cols - 1, 0)
        bl = self.index(0, self.rows - 1)
        br = self.index(self.cols - 1, self.rows - 1)
        sets = {"top": (tl, tr), "bottom": (bl, br),
                "all": (tl, tr, bl, br)}
        if which not in sets:
            raise ClothError(f"which must be top|bottom|all, got {which!r}")
        return self.pin(*sets[which])

    def move_pin(self, index, position):
        """Teleport a pinned particle (animate a held corner/rod)."""
        index = int(index)
        if index not in self._pinned:
            raise ClothError(f"particle {index} is not pinned; pin() it first")
        self.positions[index] = _vec(position, "position")
        return self

    def set_compliance(self, structural=None, shear=None, bend=None):
        """Change stiffness mid-simulation; takes effect next step.

        Compliance alpha (m/N): 0 = inextensible, 1e-5 firm fabric,
        1e-2 rubbery.  Only the kinds passed change; the rest keep
        their current value.  Works identically on the Rust and
        Python solvers (constraint compliance is synced per step).
        Returns the full ``{kind: compliance}`` dict now in force.
        """
        updates = {}
        for kind, value in (("structural", structural),
                            ("shear", shear), ("bend", bend)):
            if value is not None:
                updates[kind] = _num(value, f"{kind}_compliance", lo=0)
        if not updates:
            raise ClothError(
                "set_compliance needs at least one of "
                "structural=/shear=/bend=")
        for con in self.constraints:
            if con.kind in updates:
                con.compliance = updates[con.kind]
        self.compliances.update(updates)
        return dict(self.compliances)

    # -- colliders ----------------------------------------------------------
    def add_sphere(self, center, radius):
        self._colliders.append(("sphere", _vec(center, "center"),
                                _num(radius, "radius", lo=1e-9)))
        return self

    def add_box(self, center, size):
        s = _vec(size, "size")
        if any(v <= 0 for v in s):
            raise ClothError(f"box size must be positive, got {size!r}")
        self._colliders.append(("box", _vec(center, "center"),
                                tuple(v / 2 for v in s)))
        return self

    def add_plane(self, normal=(0, 0, 1), offset=0.0):
        n = _unit(_vec(normal, "normal"), "normal")
        self._colliders.append(("plane", n, _num(offset, "offset")))
        return self

    # -- forces -------------------------------------------------------------
    def _accelerations(self):
        """Gravity + per-triangle aerodynamic wind, as accelerations."""
        acc = [self.gravity] * len(self.positions)
        if (self.wind_strength and _len(self.wind) > 0) or self.pressure:
            acc = list(acc)
            # F = rho-ish * area * (n . (wind - v)) * n ; a = F / m_particle.
            # wind_strength folds air density + drag coefficient into one
            # directing knob (1.0 ~= light breeze on light fabric).
            m_p = self.mass / len(self.positions)
            for a, b, c in self.faces:
                pa, pb, pc = (self.positions[a], self.positions[b],
                              self.positions[c])
                n2 = _cross(_sub(pb, pa), _sub(pc, pa))   # |n2| = 2*area
                area2 = _len(n2)
                if area2 < 1e-14:
                    continue
                n = _mul(n2, 1.0 / area2)
                v_tri = _mul(_add(_add(self.velocities[a],
                                       self.velocities[b]),
                                  self.velocities[c]), 1 / 3)
                rel = _sub(self.wind, v_tri)
                f = _mul(n, (self.wind_strength * _dot(n, rel)
                             + self.pressure) * (area2 / 2) / (3 * m_p))
                for i in (a, b, c):
                    acc[i] = _add(acc[i], f)
        return acc

    # -- simulation ---------------------------------------------------------
    def step(self, dt, substeps=20, iterations=1):
        """Advance ``dt`` seconds.  Small-step XPBD: many substeps with
        1 iteration beats few substeps with many iterations, and thanks
        to compliance the stiffness stays put either way."""
        dt = _num(dt, "dt", lo=1e-9)
        substeps = _count(substeps, "substeps", 1)
        iterations = _count(iterations, "iterations", 1)
        torn = _rust().cloth_step(self, dt, substeps, iterations)
        if torn is not None:     # Rust core ran the identical solver
            self.torn += torn
            self.time += dt
            return self
        h = dt / substeps
        for _ in range(substeps):
            self._substep(h, iterations)
        self.time += dt
        return self

    def _substep(self, h, iterations):
        acc = self._accelerations()
        prev = list(self.positions)
        damp = math.exp(-self.damping * h)
        for i in range(len(self.positions)):
            if i in self._pinned:
                continue
            v = _mul(_add(self.velocities[i], _mul(acc[i], h)), damp)
            self.velocities[i] = v
            self.positions[i] = _add(self.positions[i], _mul(v, h))
        for con in self.constraints:
            con._lambda = 0.0
        contacts = {}
        for _ in range(iterations):
            for con in self.constraints:
                if con.alive:
                    self._solve(con, h)
            contacts = self._collide(prev)
            if self.self_collision:
                self._self_collide()
        # Velocity from positions (XPBD), then contact friction.
        for i in range(len(self.positions)):
            if i in self._pinned:
                self.velocities[i] = (0.0, 0.0, 0.0)
                continue
            v = _mul(_sub(self.positions[i], prev[i]), 1.0 / h)
            normal = contacts.get(i)
            if normal is not None:
                # Inelastic contact: drop the normal velocity entirely.
                # Keeping the projection's outward push as velocity
                # makes cloth pop/bounce off colliders and never settle.
                vn = _mul(normal, _dot(v, normal))
                tangent = _sub(v, vn)
                keep = max(0.0, 1.0 - self.friction * h * 24.0)
                v = _mul(tangent, keep)
            self.velocities[i] = v
        if self.tear_strain is not None:
            for con in self.constraints:
                if con.alive and con.kind == "structural":
                    d = _len(_sub(self.positions[con.a],
                                  self.positions[con.b]))
                    if d > con.rest * (1.0 + self.tear_strain):
                        con.alive = False
                        self.torn += 1

    def _solve(self, con, h):
        """One XPBD distance-constraint projection (inlined: hot loop)."""
        wa, wb = self._w[con.a], self._w[con.b]
        w_sum = wa + wb
        if w_sum == 0.0:
            return
        pa, pb = self.positions[con.a], self.positions[con.b]
        dx, dy, dz = pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist < 1e-12:
            return
        alpha_tilde = con.compliance / (h * h)
        d_lambda = (-(dist - con.rest) - alpha_tilde * con._lambda) \
            / (w_sum + alpha_tilde)
        con._lambda += d_lambda
        s = d_lambda / dist
        if wa:
            k = s * wa
            self.positions[con.a] = (pa[0] + dx * k, pa[1] + dy * k,
                                     pa[2] + dz * k)
        if wb:
            k = s * wb
            self.positions[con.b] = (pb[0] - dx * k, pb[1] - dy * k,
                                     pb[2] - dz * k)

    def _collide(self, prev=None):
        """Project particles out of colliders; return {index: normal}.

        Friction is positional (XPBD-style): a contact particle gives
        back ``friction`` of its tangential travel this substep.
        Velocity-only friction lets a draped cloth creep off a sphere
        a fraction of a millimetre per substep until it falls.
        """
        contacts = {}
        t = self.thickness
        colliders = list(self._colliders)
        if self.ground_z is not None:
            colliders.append(("plane", (0.0, 0.0, 1.0), self.ground_z))
        for i, p in enumerate(self.positions):
            if i in self._pinned:
                continue
            for kind, c, extra in colliders:
                if kind == "plane":
                    depth = extra + t - _dot(p, c)
                    if depth > 0:
                        p = _add(p, _mul(c, depth))
                        contacts[i] = c
                elif kind == "sphere":
                    delta = _sub(p, c)
                    dist, reach = _len(delta), extra + t
                    if dist < reach:
                        n = (_mul(delta, 1 / dist) if dist > 1e-12
                             else (0.0, 0.0, 1.0))
                        p = _add(c, _mul(n, reach))
                        contacts[i] = n
                else:  # box, axis-aligned
                    local = _sub(p, c)
                    if all(abs(local[k]) < extra[k] + t for k in range(3)):
                        gaps = [extra[k] + t - abs(local[k]) for k in range(3)]
                        axis = min(range(3), key=lambda k: gaps[k])
                        sign = 1.0 if local[axis] >= 0 else -1.0
                        n = tuple(sign if k == axis else 0.0
                                  for k in range(3))
                        p = _add(p, _mul(n, gaps[axis]))
                        contacts[i] = n
            if prev is not None and i in contacts and self.friction:
                n = contacts[i]
                move = _sub(p, prev[i])
                tangent = _sub(move, _mul(n, _dot(move, n)))
                p = _sub(p, _mul(tangent, self.friction))
            self.positions[i] = p
        return contacts

    def _self_collide(self):
        """Simple thickness push-apart for non-neighbour particles.

        Spatial hash, one pass per iteration.  Not a robust contact
        solver: stacked folds can still interpenetrate under load.
        """
        min_dist = max(2 * self.thickness, 1e-4)
        cell = min_dist
        grid = {}
        for i, p in enumerate(self.positions):
            key = tuple(int(math.floor(p[k] / cell)) for k in range(3))
            grid.setdefault(key, []).append(i)
        cols = self.cols
        for i, p in enumerate(self.positions):
            key = tuple(int(math.floor(p[k] / cell)) for k in range(3))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for j in grid.get((key[0] + dx, key[1] + dy,
                                           key[2] + dz), ()):
                            if j <= i:
                                continue
                            # Skip grid neighbours (constraints own them).
                            if abs(i % cols - j % cols) <= 1 and \
                               abs(i // cols - j // cols) <= 1:
                                continue
                            delta = _sub(self.positions[i],
                                         self.positions[j])
                            dist = _len(delta)
                            if dist >= min_dist or dist < 1e-12:
                                continue
                            wa = 0.0 if i in self._pinned else self._inv_mass[i]
                            wb = 0.0 if j in self._pinned else self._inv_mass[j]
                            if wa + wb == 0:
                                continue
                            push = (min_dist - dist) / (wa + wb)
                            n = _mul(delta, 1.0 / dist)
                            self.positions[i] = _add(self.positions[i],
                                                     _mul(n, push * wa))
                            self.positions[j] = _sub(self.positions[j],
                                                     _mul(n, push * wb))

    def bake(self, duration=2.0, fps=24, substeps=20, iterations=1):
        """Simulate and return per-frame positions, ready to animate.

        ``[{"time": t, "positions": [(x,y,z), ...]}]`` including frame 0.
        Advances the cloth.
        """
        duration = _num(duration, "duration", lo=0)
        fps = _num(fps, "fps", lo=1e-9)
        frames = [{"time": self.time, "positions": list(self.positions)}]
        for _ in range(round(duration * fps)):
            self.step(1.0 / fps, substeps=substeps, iterations=iterations)
            frames.append({"time": self.time,
                           "positions": list(self.positions)})
        return frames

    def bake_to_cache(self, directory, duration=1.0, fps=24,
                      substeps=20, iterations=1):
        """Bake to a disk point cache (Blender cloth cache): one
        ``frame_XXXX.json`` per frame (time/positions/velocities/
        pinned/thickness) plus ``manifest.json``.  Read back with
        :func:`load_cloth_cache_frame`; restore a frame into a
        same-size cloth with :func:`restore_cloth_cache`.
        Advances the cloth; returns the manifest dict."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        duration = _num(duration, "duration", lo=0)
        fps = _num(fps, "fps", lo=1e-9)
        frame_count = int(round(duration * fps)) + 1
        entries = []
        for frame in range(frame_count):
            name = f"frame_{frame:04d}.json"
            snap = cloth_cache(self)
            snap.update({"frame": frame, "thickness": self.thickness,
                         "cols": self.cols, "rows": self.rows})
            (directory / name).write_text(json.dumps(snap))
            entries.append({"frame": frame, "time": self.time,
                            "particles": len(self.positions),
                            "file": name})
            if frame < frame_count - 1:
                self.step(1.0 / fps, substeps=substeps,
                          iterations=iterations)
        manifest = {"kind": "cloth_cache", "fps": fps,
                    "frames": entries, "name": self.name,
                    "cols": self.cols, "rows": self.rows,
                    "thickness": self.thickness,
                    "particles": len(self.positions)}
        (directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2))
        return manifest

    def reset(self):
        self.positions = list(self._initial)
        self.velocities = [(0.0, 0.0, 0.0)] * len(self.positions)
        for con in self.constraints:
            con.alive = True
        self.torn = 0
        self.time = 0.0
        return self

    # -- measurements ---------------------------------------------------------
    def strain(self, kind="structural"):
        """(mean, max) |length-rest|/rest over alive constraints of a kind."""
        vals = []
        for con in self.constraints:
            if con.alive and (kind is None or con.kind == kind):
                d = _len(_sub(self.positions[con.a], self.positions[con.b]))
                vals.append(abs(d - con.rest) / con.rest)
        if not vals:
            return (0.0, 0.0)
        return (sum(vals) / len(vals), max(vals))

    def kinetic_energy(self):
        m_p = self.mass / len(self.positions)
        return 0.5 * m_p * sum(_dot(v, v) for v in self.velocities)

    def bounds(self):
        xs, ys, zs = zip(*self.positions)
        return ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))

    def stats(self):
        mean_s, max_s = self.strain()
        return {
            "name": self.name, "particles": self.particle_count,
            "cols": self.cols, "rows": self.rows,
            "constraints": {k: sum(1 for c in self.constraints
                                   if c.kind == k and c.alive)
                            for k in ("structural", "shear", "bend")},
            "pinned": len(self._pinned), "torn": self.torn,
            "thickness": self.thickness,
            "pressure": self.pressure,
            "time": self.time, "mean_strain": mean_s, "max_strain": max_s,
            "kinetic_energy": self.kinetic_energy(),
            "bounds": self.bounds(),
        }

    # -- mesh output ----------------------------------------------------------
    def normals(self):
        """Smooth per-vertex normals (area-weighted face normals)."""
        acc = [(0.0, 0.0, 0.0)] * len(self.positions)
        for a, b, c in self.faces:
            n = _cross(_sub(self.positions[b], self.positions[a]),
                       _sub(self.positions[c], self.positions[a]))
            for i in (a, b, c):
                acc[i] = _add(acc[i], n)
        out = []
        for n in acc:
            length = _len(n)
            out.append(_mul(n, 1 / length) if length > 1e-14
                       else (0.0, 1.0, 0.0))
        return out

    def mesh_data(self, double_sided=True):
        """``curves.MeshData`` of the current shape.  Double-sided by
        default (cloth has no inside): reversed copies of every face,
        so it renders correctly from behind with a single material."""
        try:
            from .curves import MeshData
        except ImportError:
            from curves import MeshData
        faces = list(self.faces)
        if double_sided:
            faces += [(a, c, b) for a, b, c in self.faces]
        return MeshData(tuple(self.positions), tuple(faces), self.name)

    def to_ashen_mesh(self, double_sided=True):
        """Real ``ashen_core`` Mesh of the current shape (flat-shaded,
        like the rest of ashen_easy).  Lazy numpy/core import."""
        return self.mesh_data(double_sided=double_sided).to_ashen_mesh()


# ---------------------------------------------------------------- presets
def flag(width=2.4, height=1.4, at=(0, 0, 2.2), wind=(4.0, 2.0, 0.2),
         cols=25, rows=15, **kw):
    """A flag pinned along its left edge (the pole), blowing in wind.

    ``at`` is the flag centre; put the pole at x = at[0] - width/2.
    Wind needs a sideways (y) component to billow -- pure +x wind on
    a flat XZ flag just stretches it.
    """
    kw.setdefault("wind_strength", 3.5)
    kw.setdefault("ripple", 0.015)
    cloth = Cloth(width=width, height=height, cols=cols, rows=rows, at=at,
                  orientation="vertical", wind=wind, name="flag", **kw)
    return cloth.pin_edge("left")


def curtain(width=3.0, height=2.2, at=(0, 0, 1.6), wind=(0, 0.6, 0),
            cols=29, rows=19, **kw):
    """A curtain pinned along its top edge (the rod), gentle breeze."""
    kw.setdefault("wind_strength", 0.3)
    kw.setdefault("ripple", 0.02)
    cloth = Cloth(width=width, height=height, cols=cols, rows=rows, at=at,
                  orientation="vertical", wind=wind,
                  bend_compliance=kw.pop("bend_compliance", 5e-3),
                  name="curtain", **kw)
    return cloth.pin_edge("top")


def drape(size=2.6, at=(0, 0, 2.0), cols=21, rows=21, **kw):
    """A square cloth lying flat in the air, ready to fall and drape
    over whatever collider you add (sphere/box/ground).  Nothing pinned."""
    if isinstance(size, (int, float)):
        width = height = float(size)
    else:
        width, height = (float(v) for v in size)
    return Cloth(width=width, height=height, cols=cols, rows=rows, at=at,
                 orientation="horizontal", name="drape", **kw)


def cheat_sheet():
    return (
        "ashen_easy cloth cheat sheet (XPBD, Z-up, metres)\n"
        "  flag(width, height, at, wind=(x,y,z))     pinned left edge\n"
        "  curtain(width, height, at, wind)          pinned top edge\n"
        "  drape(size, at) + .add_sphere(c, r)       falls + settles over it\n"
        "  Cloth(width, height, cols, rows, at, orientation='vertical'|'horizontal')\n"
        "  .pin_edge('top'|'bottom'|'left'|'right') .pin_corners() .pin(i,...)\n"
        "  .add_sphere(center, r) .add_box(center, size) .add_plane(n, offset)\n"
        "  .step(dt, substeps=20) .bake(duration, fps) .reset()\n"
        "  .mesh_data() .to_ashen_mesh() .stats() .strain() .bounds()\n"
        "  pressure=Pa inflates along face normals (negative = deflate)\n"
        "  compliance: 0 rigid, 1e-5 firm, 1e-2 rubbery (stiffness is\n"
        "  substep-independent -- that is XPBD). Wind needs a component\n"
        "  across the cloth face to billow it."
    )


# ================================================================ breadth
# Blender cloth sub-features on public state (sewing, pin weights, UVs,
# strain colours, cache). Hot XPBD step already runs in Rust core.

def cloth_area(cloth):
    """Current surface area m^2 summed over triangles."""
    total = 0.0
    for a, b, c in cloth.faces:
        total += 0.5 * _len(_cross(_sub(cloth.positions[b],
                                         cloth.positions[a]),
                                    _sub(cloth.positions[c],
                                         cloth.positions[a])))
    return total


def cloth_centroid(cloth):
    n = len(cloth.positions)
    return tuple(sum(p[i] for p in cloth.positions) / n for i in range(3))


def cloth_uvs(cloth):
    """Per-particle UVs over the grid (0..1 across width/height)."""
    return [(c / (cloth.cols - 1), r / (cloth.rows - 1))
            for r in range(cloth.rows) for c in range(cloth.cols)]


def strain_colours(cloth, hot=0.25):
    """Per-particle RGB strain heat-map (blue relaxed -> red at
    ``hot`` fractional stretch), for tension visualisation."""
    hot = _num(hot, "hot", lo=1e-9)
    worst = [0.0] * len(cloth.positions)
    for con in cloth.constraints:
        if not con.alive:
            continue
        stretch = abs(_len(_sub(cloth.positions[con.b],
                                cloth.positions[con.a])) - con.rest) / con.rest
        worst[con.a] = max(worst[con.a], stretch)
        worst[con.b] = max(worst[con.b], stretch)
    colours = []
    for value in worst:
        t = min(1.0, value / hot)
        colours.append((t, 0.25 * (1 - abs(t - 0.5) * 2), 1.0 - t))
    return colours


def sew_edges(cloth, edge_a="left", edge_b="right", compliance=0.0,
              shrink=0.0):
    """Sewing springs between two grid edges (Blender sewing): pairs
    matching particles along each edge with a rest length shortened by
    ``shrink`` fraction so the seam pulls closed. Returns new count."""
    edges = {
        "top": [cloth.index(c, 0) for c in range(cloth.cols)],
        "bottom": [cloth.index(c, cloth.rows - 1)
                   for c in range(cloth.cols)],
        "left": [cloth.index(0, r) for r in range(cloth.rows)],
        "right": [cloth.index(cloth.cols - 1, r)
                  for r in range(cloth.rows)],
    }
    for edge in (edge_a, edge_b):
        if edge not in edges:
            raise ClothError(f"edge must be top|bottom|left|right, got {edge!r}")
    shrink = _num(shrink, "shrink", lo=0, hi=0.99)
    compliance = _num(compliance, "compliance", lo=0)
    added = 0
    for a, b in zip(edges[edge_a], edges[edge_b]):
        if a == b:
            continue
        rest = _len(_sub(cloth.positions[a], cloth.positions[b]))
        cloth.constraints.append(Constraint(
            a, b, rest * (1.0 - shrink), compliance, "structural"))
        added += 1
    cloth._rust_cache = None
    return added


def apply_pin_weights(cloth, targets, weights, strength=1.0):
    """Soft pinning (Blender pin group weights): pull particles toward
    ``targets`` by weight*strength. Weight 1 + strength 1 = hard pin
    position. ``targets``/``weights`` are per-particle sequences.
    Returns mean pull distance applied."""
    if len(targets) != len(cloth.positions) or \
            len(weights) != len(cloth.positions):
        raise ClothError("targets/weights must match particle count "
                         f"{len(cloth.positions)}")
    strength = _num(strength, "strength", lo=0, hi=1)
    total = 0.0
    for i, (target, weight) in enumerate(zip(targets, weights)):
        w = _num(weight, "weight", lo=0, hi=1) * strength
        if not w:
            continue
        delta = _sub(_vec(target, "target"), cloth.positions[i])
        cloth.positions[i] = _add(cloth.positions[i], _mul(delta, w))
        total += _len(delta) * w
    return total / max(1, len(cloth.positions))


def set_rest_scale(cloth, scale):
    """Shrink/grow rest lengths (Blender shrink factor): scale<1 makes
    the cloth contract, >1 sag. Returns the scale applied."""
    scale = _num(scale, "scale", lo=1e-9)
    for con in cloth.constraints:
        con.rest *= scale
    cloth._rust_cache = None
    return scale


def add_wrinkles(cloth, amplitude=0.02, frequency=6.0, seed=0):
    """Deterministic wrinkle displacement along face normal direction
    (u x v), fading at pinned particles. Returns max displacement."""
    amplitude = _num(amplitude, "amplitude", lo=0)
    frequency = _num(frequency, "frequency", lo=0)
    normal = _cross(cloth.u, cloth.v)
    worst = 0.0
    for r in range(cloth.rows):
        for c in range(cloth.cols):
            i = cloth.index(c, r)
            if i in cloth._pinned:
                continue
            fu, fv = c / (cloth.cols - 1), r / (cloth.rows - 1)
            wave = math.sin((fu * frequency + seed * 0.37) * math.pi) * \
                math.sin((fv * frequency * 0.8 + seed * 0.11) * math.pi)
            offset = amplitude * wave
            cloth.positions[i] = _add(cloth.positions[i],
                                      _mul(normal, offset))
            worst = max(worst, abs(offset))
    return worst


def tear_at(cloth, center, radius):
    """Cut every constraint whose midpoint lies within ``radius`` of
    ``center`` (manual tear). Returns constraints cut."""
    center = _vec(center, "center")
    radius = _num(radius, "radius", lo=0)
    cut = 0
    for con in cloth.constraints:
        if not con.alive:
            continue
        mid = _mul(_add(cloth.positions[con.a], cloth.positions[con.b]), 0.5)
        if _len(_sub(mid, center)) <= radius:
            con.alive = False
            cut += 1
    cloth.torn += cut
    cloth._rust_cache = None
    return cut


def gust_wind(base, time, gust_strength=1.0, gust_period=2.0):
    """Time-varying wind vector: base + sinusoidal gust along base
    direction (Blender wind noise/gust). Pure function of time."""
    base = _vec(base, "base")
    gust_period = _num(gust_period, "gust_period", lo=1e-9)
    phase = 2 * math.pi * float(time) / gust_period
    factor = 1.0 + float(gust_strength) * (0.5 * math.sin(phase)
                                           + 0.25 * math.sin(phase * 2.7))
    return _mul(base, max(0.0, factor))


def wet_cloth(cloth, wetness=0.5):
    """Wet fabric: heavier (mass +60% at full wet) and more damped.
    Returns (mass, damping) now in force. Call once per change."""
    wetness = _num(wetness, "wetness", lo=0, hi=1)
    cloth.mass *= 1.0 + 0.6 * wetness
    cloth.damping += 0.35 * wetness
    particle_mass = cloth.mass / len(cloth.positions)
    cloth._inv_mass = [1.0 / particle_mass] * len(cloth.positions)
    cloth._w = [0.0 if i in cloth._pinned else cloth._inv_mass[i]
                for i in range(len(cloth.positions))]
    cloth._rust_cache = None
    return cloth.mass, cloth.damping


def cloth_cache(cloth):
    """JSON-able snapshot (positions/velocities/pins/time) for a
    point-cache style save; restore with restore_cloth_cache()."""
    return {"name": cloth.name, "time": cloth.time,
            "positions": [list(p) for p in cloth.positions],
            "velocities": [list(v) for v in cloth.velocities],
            "pinned": sorted(cloth._pinned), "torn": cloth.torn}


def restore_cloth_cache(cloth, cache):
    """Restore a cloth_cache() snapshot into a same-size cloth."""
    if len(cache["positions"]) != len(cloth.positions):
        raise ClothError(
            f"cache has {len(cache['positions'])} particles, cloth has "
            f"{len(cloth.positions)}; rebuild the same cols/rows")
    cloth.positions = [_vec(p, "position") for p in cache["positions"]]
    cloth.velocities = [_vec(v, "velocity") for v in cache["velocities"]]
    cloth.time = float(cache.get("time", 0.0))
    cloth.torn = int(cache.get("torn", 0))
    cloth._pinned = set()
    cloth._w = list(cloth._inv_mass)
    if cache.get("pinned"):
        cloth.pin(*cache["pinned"])
    cloth._rust_cache = None
    return cloth


def load_cloth_cache_frame(directory, frame):
    """One baked cloth cache frame dict (see Cloth.bake_to_cache).

    Raises ClothError for a missing manifest/frame instead of
    returning empty data."""
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise ClothError(f"no cloth cache manifest in {directory}")
    manifest = json.loads(manifest_path.read_text())
    frames = manifest.get("frames", [])
    if not 0 <= int(frame) < len(frames):
        raise ClothError(
            f"cloth cache frame {frame} out of range 0..{len(frames)-1}")
    entry = frames[int(frame)]
    data = json.loads((directory / entry["file"]).read_text())
    data["manifest"] = manifest
    return data


def solidify_positions(cloth, thickness=0.01):
    """Offset shell positions along vertex normals (solidify modifier
    data): returns (front, back) position lists."""
    thickness = _num(thickness, "thickness", lo=0)
    normals = cloth.normals()
    half = thickness / 2.0
    front = [_add(p, _mul(n, half)) for p, n in zip(cloth.positions, normals)]
    back = [_sub(p, _mul(n, half)) for p, n in zip(cloth.positions, normals)]
    return front, back


__all__ += ["cloth_area", "cloth_centroid", "cloth_uvs", "strain_colours",
            "sew_edges", "apply_pin_weights", "set_rest_scale",
            "add_wrinkles", "tear_at", "gust_wind", "wet_cloth",
            "cloth_cache", "restore_cloth_cache", "solidify_positions",
            "load_cloth_cache_frame"]
