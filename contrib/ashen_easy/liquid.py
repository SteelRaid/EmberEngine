"""Easy liquid simulation for Ashen (Z-up): FLIP/PIC and SPH.

Two real solvers behind one small API, for an AI (or human) directing
a shot -- a dam break, a splash, a pour -- not a Blender/Mantaflow
replacement::

    from liquid import dam_break, drop, Liquid

    sim = dam_break()                  # FLIP, ready to step
    for _ in range(48):
        sim.step(1 / 24)
    points = sim.positions()           # [(x, y, z), ...] metres
    print(sim.stats())                 # count, energy, divergence, ...
    sim.to_vdb("liquid.vdb")           # density + velocity grids
    sim.save_points_ply("liquid.ply")

    sph = Liquid(method="sph", size=(2, 1, 1.5))
    sph.fill_box((0.05, 0.05, 0.05), (0.7, 0.95, 0.9), spacing=0.05)
    sph.step(1 / 24)

FLIP (default): particles carry velocity; each step transfers to a
staggered MAC grid, adds gravity, solves the pressure Poisson
equation (matrix-free conjugate gradient, solid = Neumann, air =
Dirichlet p=0) so the grid velocity is divergence-free, transfers
back with ``flip_ratio`` blending FLIP (particle keeps its velocity
plus the grid *change*) against PIC (particle takes the grid
velocity), then advects.  ``stats()["divergence_rms"]`` is measured
on the projected grid, so incompressibility is checkable, not claimed.

SPH: weakly-compressible SPH (WCSPH) -- poly6 density, spiky-gradient
pressure with a Tait equation of state, viscosity laplacian, XSPH
velocity smoothing, spatial-hash neighbours.  No grid, no pressure
solve; density wobbles a few percent by design (that is what
"weakly compressible" means) and ``stats()["density_error"]`` says
by how much.

Depth (Blender/Mantaflow-shaped, shot scale): ``transfer="apic"``
(affine particle-in-cell: each particle carries a 3x3 velocity
gradient, so rotation/vorticity survives the grid round-trip far
better than PIC) alongside FLIP/PIC blending; FLIP grid viscosity
(``flip_viscosity``, kinematic m^2/s, explicit MAC Laplacian
diffusion before projection -- honey vs water); surface tension
(``surface_tension`` gamma in N/m, water = 0.072, shot scale often
0.1-1 (pure FLIP at high gamma breaks droplets up -- use PIC/APIC): Akinci et al. cohesion kernel applied to both solvers, so a
zero-g droplet pulls itself round and two droplets merge); moving
AABB obstacles (``add_obstacle(..., velocity=...)``, one-way, bounce
off domain walls); outflow sinks (``add_outflow`` -- particles that
enter are removed and counted in ``stats().removed_particles``);
particle reseeding (``reseed()`` tops up under-filled fluid cells
and thins over-filled ones, fighting FLIP clumping); exact state
save/resume (``save_state``/``Liquid.load_state``, npz) and a disk
bake cache (``bake_to_cache`` + ``load_cache_frame``: per-frame
npz particles, optional marching-cubes OBJ sequence, manifest).

Shared: axis-aligned box domain (walls on all sides), AABB
obstacles, particle emitters (inflow), deterministic seeded jitter,
substepping for stability, density voxelisation + surface export
(smooth marching-cubes OBJ via liquid_surface, density or SDF
level-set, or voxel-face OBJ), point PLY/OBJ, VDB export via
vdb_io.  When the optional Rust core is present (rust_accel.py,
ASHEN_RUST=0 disables it) both solvers' hot loops run in Rust with
the same API and results to solver tolerance; the depth features
above (APIC, FLIP viscosity, surface tension, moving obstacles)
run the Python solver instead, automatically -- same API, slower,
never silently dropped.  Foam/spray/bubble secondaries live in
liquid_surface.FoamSpray.  numpy is required (it is an Ashen Core
dependency); without it construction raises ImportError saying so.

Honest limits: shot scale only (<= 60,000 particles, FLIP grid
<= 262,144 cells); no two-way rigid coupling (obstacles are
kinematic and one-way), no narrow-band level set (the SDF surface
is reconstructed from particles at export), surface tension is a
cohesion force, not a curvature/pressure-jump solve, reseeding is
explicit (call it), not automatic.  Units: metres, seconds,
kg/m^3 (water = 1000).
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

__all__ = [
    "Liquid", "Emitter", "Stats", "dam_break", "drop", "pour",
    "PRESETS", "make_liquid", "HAS_NUMPY",
    "load_cache_frame", "read_cache_manifest",
]

HAS_NUMPY = _np is not None


def _rust():
    try:
        from . import rust_accel
    except ImportError:
        import rust_accel
    return rust_accel
_MAX_PARTICLES = 60_000
_MAX_CELLS = 262_144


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


@dataclass(frozen=True)
class Emitter:
    """Inflow: spawn particles in a box at ``rate``/s with ``velocity``."""
    minimum: tuple
    maximum: tuple
    velocity: tuple = (0.0, 0.0, -1.0)
    rate: float = 200.0
    start: float = 0.0
    stop: float = math.inf

    def __post_init__(self):
        object.__setattr__(self, "minimum", _vec(self.minimum, "minimum"))
        object.__setattr__(self, "maximum", _vec(self.maximum, "maximum"))
        object.__setattr__(self, "velocity", _vec(self.velocity, "velocity"))
        if any(self.maximum[a] <= self.minimum[a] for a in range(3)):
            raise ValueError("emitter maximum must exceed minimum per axis")
        object.__setattr__(self, "rate", _num(self.rate, "rate", lo=0.0))


@dataclass(frozen=True)
class Stats:
    particles: int
    time: float
    kinetic_energy: float       # joules, using particle mass
    momentum: tuple             # kg m/s
    max_speed: float            # m/s
    mean_speed: float
    bbox_min: tuple
    bbox_max: tuple
    centroid: tuple
    divergence_rms: float       # FLIP: projected grid, 1/s; SPH: 0.0
    density_error: float        # SPH: mean |rho-rho0|/rho0; FLIP: 0.0
    substeps_last: int
    removed_particles: int = 0  # outflow sinks + reseed thinning
    emitted_particles: int = 0  # inflow/emitter spawns (cumulative)


class Liquid:
    """Liquid particles in a box domain ``origin .. origin+size``.

    ``method``: "flip" (grid pressure projection, default) or "sph".
    FLIP grid: ``resolution`` cells (default derived from size at
    ~0.05 m cells, capped); ``flip_ratio`` 0=PIC .. 1=pure FLIP;
    ``transfer`` "flip" (ratio blend, default), "pic" or "apic"
    (affine, keeps rotation); ``flip_viscosity`` kinematic m^2/s
    (0 = water-thin, ~0.01-0.1 = honey at shot scale).
    SPH: ``smoothing`` kernel radius h (default 2.2x fill spacing,
    set on first fill if not given), ``stiffness`` Tait k,
    ``viscosity`` mu.  ``surface_tension`` gamma N/m applies to
    both solvers (0 = off, water 0.072).  ``rest_density`` 1000 =
    water.
    """

    def __init__(self, method="flip", size=(2.0, 1.0, 1.5),
                 origin=(0.0, 0.0, 0.0), gravity=(0.0, 0.0, -9.81),
                 resolution=None, flip_ratio=0.95,
                 rest_density=1000.0, smoothing=None, stiffness=200.0,
                 viscosity=0.05, xsph=0.1, seed=0,
                 transfer="flip", flip_viscosity=0.0,
                 surface_tension=0.0):
        if _np is None:
            raise ImportError(
                "liquid needs numpy (an Ashen Core dependency); "
                "install numpy to use FLIP/SPH")
        if method not in ("flip", "sph"):
            raise ValueError(f"method must be 'flip' or 'sph', got {method!r}")
        self.method = method
        self.size = _vec(size, "size")
        if any(s <= 0 for s in self.size):
            raise ValueError(f"size must be positive, got {size!r}")
        self.origin = _vec(origin, "origin")
        self.gravity = _vec(gravity, "gravity")
        self.flip_ratio = _num(flip_ratio, "flip_ratio", lo=0.0, hi=1.0)
        self.rest_density = _num(rest_density, "rest_density", lo=1e-6)
        self.smoothing = None if smoothing is None else \
            _num(smoothing, "smoothing", lo=1e-6)
        self.stiffness = _num(stiffness, "stiffness", lo=0.0)
        self.viscosity = _num(viscosity, "viscosity", lo=0.0)
        self.xsph = _num(xsph, "xsph", lo=0.0, hi=1.0)
        if transfer not in ("flip", "pic", "apic"):
            raise ValueError(
                f"transfer must be 'flip', 'pic' or 'apic', "
                f"got {transfer!r}")
        self.transfer = transfer
        self.flip_viscosity = _num(flip_viscosity, "flip_viscosity",
                                   lo=0.0)
        self.surface_tension = _num(surface_tension,
                                    "surface_tension", lo=0.0)
        self.seed = int(seed)
        self._rng = random.Random(self.seed)
        if resolution is None:
            resolution = tuple(
                max(4, min(64, round(s / 0.05))) for s in self.size)
        try:
            res = tuple(int(r) for r in resolution)
        except (TypeError, ValueError) as exc:
            raise ValueError("resolution must be three ints") from exc
        if len(res) != 3 or any(r < 2 or r > 128 for r in res):
            raise ValueError(f"resolution axes must be 2..128, got {res}")
        if res[0] * res[1] * res[2] > _MAX_CELLS:
            raise ValueError(
                f"resolution {res} is {res[0]*res[1]*res[2]} cells; "
                f"keep it <= {_MAX_CELLS} (shot scale, low RAM)")
        self.resolution = res
        self.cell = tuple(self.size[a] / res[a] for a in range(3))
        np = _np
        self._pos = np.zeros((0, 3))
        self._vel = np.zeros((0, 3))
        self._density = np.zeros(0)
        self._affine = np.zeros((0, 3, 3))   # APIC velocity gradient
        self._spacing = None
        self.obstacles = []        # [(min, max)] AABBs
        self._obstacle_vel = []    # parallel [(vx, vy, vz)]
        self.outflows = []         # [(min, max)] sink AABBs
        self.removed_particles = 0
        self.emitted_particles = 0
        self.emitters = []
        self._emit_acc = []
        self.time = 0.0
        self._divergence_rms = 0.0
        self._substeps_last = 0
        nx, ny, nz = res
        self._solid = np.zeros((nz, ny, nx), dtype=bool)

    def __len__(self):
        return len(self._pos)

    def __repr__(self):
        s = self.stats()
        return (f"Liquid({self.method}, particles={s.particles}, "
                f"t={s.time:.2f}s, max_speed={s.max_speed:.2f} m/s, "
                f"div_rms={s.divergence_rms:.3g}, "
                f"density_err={s.density_error:.3%})")

    # ------------------------------------------------------------ setup
    def add_obstacle(self, minimum, maximum, velocity=(0, 0, 0)):
        """Solid AABB (one-way: liquid cannot enter it).

        ``velocity`` makes it kinematic: it translates each substep,
        pushes liquid ahead of it (particles it displaces inherit
        its velocity on the push axis) and bounces off domain walls.
        Moving obstacles run the Python solver (Rust core is static).
        """
        lo, hi = _vec(minimum, "minimum"), _vec(maximum, "maximum")
        if any(hi[a] <= lo[a] for a in range(3)):
            raise ValueError("obstacle maximum must exceed minimum")
        self.obstacles.append((lo, hi))
        self._obstacle_vel.append(_vec(velocity, "velocity"))
        self._rebuild_solid()
        return self

    def _rebuild_solid(self):
        nx, ny, nz = self.resolution
        self._solid = _np.zeros((nz, ny, nx), dtype=bool)
        xs = self.origin[0] + (_np.arange(nx) + 0.5) * self.cell[0]
        ys = self.origin[1] + (_np.arange(ny) + 0.5) * self.cell[1]
        zs = self.origin[2] + (_np.arange(nz) + 0.5) * self.cell[2]
        for lo, hi in self.obstacles:
            ix = (xs >= lo[0]) & (xs <= hi[0])
            iy = (ys >= lo[1]) & (ys <= hi[1])
            iz = (zs >= lo[2]) & (zs <= hi[2])
            self._solid[_np.ix_(iz, iy, ix)] = True

    def _move_obstacles(self, dt):
        if not any(any(v) for v in self._obstacle_vel):
            return
        moved = False
        for idx, (lo, hi) in enumerate(self.obstacles):
            vel = list(self._obstacle_vel[idx])
            if not any(vel):
                continue
            lo, hi = list(lo), list(hi)
            for a in range(3):
                shift = vel[a] * dt
                dom_lo = self.origin[a]
                dom_hi = self.origin[a] + self.size[a]
                if lo[a] + shift < dom_lo:
                    shift = dom_lo - lo[a]
                    vel[a] = abs(vel[a])
                elif hi[a] + shift > dom_hi:
                    shift = dom_hi - hi[a]
                    vel[a] = -abs(vel[a])
                lo[a] += shift
                hi[a] += shift
            self.obstacles[idx] = (tuple(lo), tuple(hi))
            self._obstacle_vel[idx] = tuple(vel)
            moved = True
        if moved:
            self._rebuild_solid()

    def add_outflow(self, minimum, maximum):
        """Sink AABB: particles entering it are removed (counted in
        ``stats().removed_particles``).  Blender's outflow object."""
        lo, hi = _vec(minimum, "minimum"), _vec(maximum, "maximum")
        if any(hi[a] <= lo[a] for a in range(3)):
            raise ValueError("outflow maximum must exceed minimum")
        self.outflows.append((lo, hi))
        return self

    def _apply_outflows(self):
        if not self.outflows or not len(self._pos):
            return
        keep = _np.ones(len(self._pos), dtype=bool)
        for lo, hi in self.outflows:
            keep &= ~_np.all((self._pos >= lo) & (self._pos <= hi),
                              axis=1)
        removed = int((~keep).sum())
        if removed:
            self.removed_particles += removed
            self._pos, self._vel = self._pos[keep], self._vel[keep]
            self._density = self._density[keep] \
                if len(self._density) == len(keep) else \
                _np.full(len(self._pos), self.rest_density)
            self._affine = self._affine[keep] \
                if len(self._affine) == len(keep) else \
                _np.zeros((len(self._pos), 3, 3))

    def add_emitter(self, minimum, maximum, velocity=(0, 0, -1),
                    rate=200.0, start=0.0, stop=math.inf):
        emitter = Emitter(minimum, maximum, velocity, rate, start, stop)
        self.emitters.append(emitter)
        self._emit_acc.append(0.0)
        return emitter

    def add_inflow(self, minimum, maximum, velocity=(0, 0, -1),
                   rate=200.0, start=0.0, stop=math.inf):
        """Blender inflow object: continuous spawn in a box at
        ``rate`` particles/s (same solver path as ``add_emitter``;
        spawns counted in ``stats().emitted_particles``).  Pair
        with ``add_outflow`` for a through-flow tank."""
        return self.add_emitter(minimum, maximum, velocity=velocity,
                                rate=rate, start=start, stop=stop)

    def _append(self, pos, vel):
        np = _np
        if len(self._pos) + len(pos) > _MAX_PARTICLES:
            raise ValueError(
                f"particle cap {_MAX_PARTICLES} exceeded "
                f"({len(self._pos)} + {len(pos)}); use larger spacing")
        self._pos = np.vstack([self._pos, pos]) if len(self._pos) else pos
        self._vel = np.vstack([self._vel, vel]) if len(self._vel) else vel
        self._affine = np.vstack(
            [self._affine, np.zeros((len(pos), 3, 3))]) \
            if len(self._affine) else np.zeros((len(pos), 3, 3))
        self._density = np.full(len(self._pos), self.rest_density)
        self._clamp_to_domain()

    def fill_box(self, minimum, maximum, spacing=None, velocity=(0, 0, 0),
                 jitter=0.15):
        """Fill an AABB with a jittered lattice of particles."""
        lo, hi = _vec(minimum, "minimum"), _vec(maximum, "maximum")
        if any(hi[a] <= lo[a] for a in range(3)):
            raise ValueError("fill maximum must exceed minimum")
        spacing = self._default_spacing(spacing)
        jitter = _num(jitter, "jitter", lo=0.0, hi=0.5)
        axes = []
        for a in range(3):
            n = max(1, int((hi[a] - lo[a]) / spacing))
            axes.append(lo[a] + ( _np.arange(n) + 0.5) * spacing)
        zz, yy, xx = _np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
        pos = _np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
        if jitter:
            rng = _np.random.default_rng(self.seed + len(self._pos))
            pos = pos + rng.uniform(-jitter, jitter, pos.shape) * spacing
        vel = _np.tile(_vec(velocity, "velocity"), (len(pos), 1))
        self._append(pos, vel)
        return self

    def fill_sphere(self, center, radius, spacing=None, velocity=(0, 0, 0),
                    jitter=0.15):
        center = _vec(center, "center")
        radius = _num(radius, "radius", lo=1e-6)
        spacing = self._default_spacing(spacing)
        lo = tuple(center[a] - radius for a in range(3))
        hi = tuple(center[a] + radius for a in range(3))
        before = len(self._pos)
        self.fill_box(lo, hi, spacing=spacing, velocity=velocity,
                      jitter=jitter)
        keep = _np.linalg.norm(self._pos[before:] - center, axis=1) <= radius
        self._pos = _np.vstack([self._pos[:before],
                                self._pos[before:][keep]])
        self._vel = _np.vstack([self._vel[:before],
                                self._vel[before:][keep]])
        self._affine = _np.vstack([self._affine[:before],
                                   self._affine[before:][keep]])
        self._density = _np.full(len(self._pos), self.rest_density)
        return self

    def _default_spacing(self, spacing):
        if spacing is None:
            spacing = min(self.cell) * 0.55 if self.method == "flip" \
                else 0.04
        spacing = _num(spacing, "spacing", lo=1e-5)
        self._spacing = spacing
        if self.method == "sph" and self.smoothing is None:
            self.smoothing = 2.2 * spacing
        return spacing

    def clear(self):
        self._pos = _np.zeros((0, 3))
        self._vel = _np.zeros((0, 3))
        self._density = _np.zeros(0)
        self._affine = _np.zeros((0, 3, 3))
        self.time = 0.0
        self.removed_particles = 0
        self.emitted_particles = 0
        return self

    # ------------------------------------------------------------- read
    def positions(self):
        return [tuple(p) for p in self._pos.tolist()]

    def velocities(self):
        return [tuple(v) for v in self._vel.tolist()]

    @property
    def particle_mass(self):
        spacing = self._spacing or min(self.cell) * 0.55
        return self.rest_density * spacing ** 3

    def stats(self):
        np = _np
        n = len(self._pos)
        if n == 0:
            zero = (0.0, 0.0, 0.0)
            return Stats(0, self.time, 0.0, zero, 0.0, 0.0, zero, zero,
                         zero, self._divergence_rms, 0.0,
                         self._substeps_last, self.removed_particles,
                         self.emitted_particles)
        speeds = np.linalg.norm(self._vel, axis=1)
        mass = self.particle_mass
        density_error = float(np.mean(
            np.abs(self._density - self.rest_density) / self.rest_density)) \
            if self.method == "sph" and len(self._density) else 0.0
        return Stats(
            particles=n, time=self.time,
            kinetic_energy=float(0.5 * mass * np.sum(speeds ** 2)),
            momentum=tuple((mass * self._vel.sum(axis=0)).tolist()),
            max_speed=float(speeds.max()), mean_speed=float(speeds.mean()),
            bbox_min=tuple(self._pos.min(axis=0).tolist()),
            bbox_max=tuple(self._pos.max(axis=0).tolist()),
            centroid=tuple(self._pos.mean(axis=0).tolist()),
            divergence_rms=self._divergence_rms,
            density_error=density_error,
            substeps_last=self._substeps_last,
            removed_particles=self.removed_particles,
            emitted_particles=self.emitted_particles)

    # ------------------------------------------------------------- step
    def step(self, dt, substeps=None):
        """Advance ``dt`` seconds (auto-substeps for CFL stability)."""
        dt = _num(dt, "dt", lo=0.0)
        if dt == 0.0:
            return self
        if substeps is None:
            vmax = float(_np.linalg.norm(self._vel, axis=1).max()) \
                if len(self._vel) else 0.0
            h = min(self.cell) if self.method == "flip" \
                else (self.smoothing or 0.09)
            if self.method == "sph":
                # acoustic CFL: dt must resolve sound speed sqrt(k)
                cfl = 0.25 * h / (math.sqrt(max(self.stiffness, 1.0))
                                  + vmax)
                cap = 1 / 120
            else:
                cfl = 0.4 * h / max(vmax, 1.0)
                cap = 1 / 60
            substeps = max(1, min(240, math.ceil(dt / min(cap, cfl))))
        substeps = int(substeps)
        if substeps < 1:
            raise ValueError("substeps must be >= 1")
        self._substeps_last = substeps
        h = dt / substeps
        # Depth features the Rust core does not implement run the
        # Python solver -- automatically, never silently dropped.
        python_only = (
            self.surface_tension > 0
            or any(any(v) for v in self._obstacle_vel)
            or (self.method == "flip"
                and (self.transfer != "flip"
                     or self.flip_viscosity > 0)))
        for _ in range(substeps):
            self._emit(h)
            self._move_obstacles(h)
            if len(self._pos):
                if self.method == "flip":
                    div = None if python_only else \
                        _rust().flip_step(self, h)
                    if div is None:
                        self._step_flip(h)
                    else:
                        self._divergence_rms = div
                elif python_only or not _rust().sph_step(self, h):
                    self._step_sph(h)
            self._apply_outflows()
            self.time += h
        return self

    def bake(self, duration, fps=24):
        """Step and record frames: [{time, positions, stats}]."""
        duration = _num(duration, "duration", lo=0.0)
        fps = _num(fps, "fps", lo=1e-6)
        frames = []
        for frame in range(int(round(duration * fps)) + 1):
            frames.append({"time": self.time,
                           "positions": self.positions(),
                           "stats": self.stats()})
            if frame < int(round(duration * fps)):
                self.step(1.0 / fps)
        return frames

    def reseed(self, target_per_cell=None, max_add=None):
        """Top up under-filled fluid cells, thin over-filled ones.

        FLIP particles clump in violent motion, leaving holes the
        surface mesh shows as dents.  Cells (at sim resolution)
        that contain liquid but fewer than ``target_per_cell``
        particles gain jittered particles at the cell's mean
        velocity; cells above twice the target lose their excess.
        Only interior cells (all neighbours occupied) are topped
        up -- surface cells are legitimately partial.  Default
        target = median interior-cell count, so reseeding evens
        the distribution without inflating volume (an absolute
        fill-density target measured +30% particles in one call).
        Returns (added, removed).  Deterministic per seed+time.
        """
        np = _np
        if not len(self._pos):
            return 0, 0
        nx, ny, nz = self.resolution

        def interior_mask(counts):
            occupied = (counts.reshape(nz, ny, nx) > 0) | self._solid
            interior = np.ones_like(occupied)
            for axis in range(3):
                for shift in (-1, 1):
                    nb = np.roll(occupied, shift, axis=axis)
                    sl = [slice(None)] * 3
                    sl[axis] = 0 if shift == 1 else -1
                    nb[tuple(sl)] = True  # wall counts as filled
                    interior &= nb
            return interior.ravel()

        coords = ((self._pos - np.array(self.origin))
                  / np.array(self.cell)).astype(int)
        coords = np.clip(coords, 0, [nx - 1, ny - 1, nz - 1])
        flat_cell = (coords[:, 2] * ny + coords[:, 1]) * nx \
            + coords[:, 0]
        counts = np.bincount(flat_cell, minlength=nx * ny * nz)
        if target_per_cell is None:
            interior_counts = counts[interior_mask(counts)
                                     & (counts > 0)]
            target_per_cell = max(
                2, round(float(np.median(interior_counts)))) \
                if len(interior_counts) else 2
        target = int(_num(target_per_cell, "target_per_cell", lo=1))
        # thin over-filled cells first (keep the first 2*target)
        seen = np.zeros_like(counts)
        keep = np.ones(len(self._pos), dtype=bool)
        order = np.argsort(flat_cell, kind="stable")
        for row in order:
            cell = flat_cell[row]
            seen[cell] += 1
            if seen[cell] > 2 * target:
                keep[row] = False
        removed = int((~keep).sum())
        if removed:
            self._pos, self._vel = self._pos[keep], self._vel[keep]
            self._affine = self._affine[keep]
            self._density = np.full(len(self._pos), self.rest_density)
            self.removed_particles += removed
            coords = coords[keep]
            flat_cell = flat_cell[keep]
            counts = np.bincount(flat_cell, minlength=nx * ny * nz)
        # top up under-filled fluid cells (not solid, not empty air)
        rng = np.random.default_rng(
            self.seed * 7919 + int(self.time * 1e6) + len(self._pos))
        vel_grid = self.velocity_grid()
        new_pos, new_vel = [], []
        budget = _MAX_PARTICLES - len(self._pos)
        if max_add is not None:
            budget = min(budget, int(_num(max_add, "max_add", lo=0)))
        solid_flat = self._solid.ravel()
        for cell in np.nonzero((counts > 0) & (counts < target)
                               & interior_mask(counts))[0]:
            if budget <= 0:
                break
            if solid_flat[cell]:
                continue
            need = min(target - int(counts[cell]), budget)
            k, rem = divmod(int(cell), nx * ny)
            j, i = divmod(rem, nx)
            centre = np.array(self.origin) + np.array(
                [i + 0.5, j + 0.5, k + 0.5]) * np.array(self.cell)
            jitter = rng.uniform(-0.4, 0.4, (need, 3)) \
                * np.array(self.cell)
            new_pos.append(centre + jitter)
            new_vel.append(np.tile(vel_grid[k, j, i], (need, 1)))
            budget -= need
        added = 0
        if new_pos:
            pos = np.vstack(new_pos)
            vel = np.vstack(new_vel)
            added = len(pos)
            self._pos = np.vstack([self._pos, pos])
            self._vel = np.vstack([self._vel, vel])
            self._affine = np.vstack(
                [self._affine, np.zeros((added, 3, 3))])
            self._density = np.full(len(self._pos), self.rest_density)
            self._clamp_to_domain()
        return added, removed

    # ------------------------------------------------- state / disk cache
    def _state_dict(self):
        return {
            "method": self.method, "size": list(self.size),
            "origin": list(self.origin), "gravity": list(self.gravity),
            "resolution": list(self.resolution),
            "flip_ratio": self.flip_ratio,
            "rest_density": self.rest_density,
            "smoothing": self.smoothing, "stiffness": self.stiffness,
            "viscosity": self.viscosity, "xsph": self.xsph,
            "seed": self.seed, "transfer": self.transfer,
            "flip_viscosity": self.flip_viscosity,
            "surface_tension": self.surface_tension,
            "spacing": self._spacing, "time": self.time,
            "removed_particles": self.removed_particles,
            "emitted_particles": self.emitted_particles,
            "obstacles": [[list(lo), list(hi), list(v)] for (lo, hi), v
                          in zip(self.obstacles, self._obstacle_vel)],
            "outflows": [[list(lo), list(hi)]
                         for lo, hi in self.outflows],
            "emitters": [{"minimum": list(e.minimum),
                          "maximum": list(e.maximum),
                          "velocity": list(e.velocity),
                          "rate": e.rate, "start": e.start,
                          "stop": None if e.stop == math.inf
                          else e.stop}
                         for e in self.emitters],
            "emit_acc": list(self._emit_acc),
        }

    def save_state(self, path):
        """Exact resumable state (npz: particles + JSON metadata).

        ``Liquid.load_state`` continues bit-identically on the
        Python solver (emitter accumulators and APIC affine state
        included) -- Blender's resumable cache, shot scale."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            _np.savez(handle, pos=self._pos, vel=self._vel,
                      density=self._density, affine=self._affine,
                      meta=_np.array(json.dumps(self._state_dict())))
        return path

    @classmethod
    def load_state(cls, path):
        with open(path, "rb") as handle:
            data = _np.load(handle, allow_pickle=False)
            meta = json.loads(str(data["meta"]))
            pos, vel = data["pos"], data["vel"]
            density, affine = data["density"], data["affine"]
        sim = cls(method=meta["method"], size=tuple(meta["size"]),
                  origin=tuple(meta["origin"]),
                  gravity=tuple(meta["gravity"]),
                  resolution=tuple(meta["resolution"]),
                  flip_ratio=meta["flip_ratio"],
                  rest_density=meta["rest_density"],
                  smoothing=meta["smoothing"],
                  stiffness=meta["stiffness"],
                  viscosity=meta["viscosity"], xsph=meta["xsph"],
                  seed=meta["seed"], transfer=meta["transfer"],
                  flip_viscosity=meta["flip_viscosity"],
                  surface_tension=meta["surface_tension"])
        for lo, hi, vel_obs in meta["obstacles"]:
            sim.add_obstacle(tuple(lo), tuple(hi),
                             velocity=tuple(vel_obs))
        for lo, hi in meta["outflows"]:
            sim.add_outflow(tuple(lo), tuple(hi))
        for e in meta["emitters"]:
            sim.add_emitter(tuple(e["minimum"]), tuple(e["maximum"]),
                            velocity=tuple(e["velocity"]),
                            rate=e["rate"], start=e["start"],
                            stop=math.inf if e["stop"] is None
                            else e["stop"])
        sim._emit_acc = list(meta["emit_acc"])
        sim._pos = _np.asarray(pos, dtype=float).reshape(-1, 3)
        sim._vel = _np.asarray(vel, dtype=float).reshape(-1, 3)
        sim._density = _np.asarray(density, dtype=float)
        sim._affine = _np.asarray(affine, dtype=float).reshape(-1, 3, 3)
        sim._spacing = meta["spacing"]
        sim.time = meta["time"]
        sim.removed_particles = meta["removed_particles"]
        sim.emitted_particles = meta.get("emitted_particles", 0)
        return sim

    def bake_to_cache(self, directory, duration, fps=24,
                      surface=False, surface_method="density"):
        """Bake frames to a disk cache directory (Blender-style):
        ``frame_XXXX.npz`` particles per frame, optional
        ``surface_XXXX.obj`` marching-cubes sequence, and
        ``manifest.json``.  Read back with ``load_cache_frame``.
        Returns the manifest dict."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        duration = _num(duration, "duration", lo=0.0)
        fps = _num(fps, "fps", lo=1e-6)
        frame_count = int(round(duration * fps)) + 1
        entries = []
        for frame in range(frame_count):
            name = f"frame_{frame:04d}.npz"
            with open(directory / name, "wb") as handle:
                _np.savez(handle, pos=self._pos, vel=self._vel,
                          time=_np.array(self.time))
            entry = {"frame": frame, "time": self.time,
                     "particles": len(self._pos), "file": name}
            if surface:
                try:
                    from .liquid_surface import surface_mesh
                except ImportError:
                    from liquid_surface import surface_mesh
                mesh = surface_mesh(self, method=surface_method,
                                    velocities=True)
                obj_name = f"surface_{frame:04d}.obj"
                mesh.save_obj(directory / obj_name)
                entry["surface"] = obj_name
                entry["surface_faces"] = len(mesh.faces)
                entry["surface_volume"] = mesh.volume()
                entry["surface_watertight"] = mesh.is_watertight()
            entries.append(entry)
            if frame < frame_count - 1:
                self.step(1.0 / fps)
        manifest = {"fps": fps, "frames": entries,
                    "method": self.method, "transfer": self.transfer,
                    "size": list(self.size),
                    "resolution": list(self.resolution),
                    "viscosity": self.viscosity,
                    "flip_viscosity": self.flip_viscosity,
                    "emitted_particles": self.emitted_particles,
                    "removed_particles": self.removed_particles,
                    "emitters": len(self.emitters),
                    "outflows": len(self.outflows)}
        (directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2))
        return manifest

    def _emit(self, dt):
        for idx, emitter in enumerate(self.emitters):
            # epsilon: accumulated substep time lands a hair below
            # an exact stop boundary and would emit one extra burst
            if not (emitter.start - 1e-9 <= self.time
                    < emitter.stop - 1e-9):
                continue
            self._emit_acc[idx] += emitter.rate * dt
            count = int(self._emit_acc[idx])
            if count <= 0:
                continue
            self._emit_acc[idx] -= count
            count = min(count, _MAX_PARTICLES - len(self._pos))
            if count <= 0:
                continue
            rng = _np.random.default_rng(
                self.seed * 1_000_003 + int(self.time * 1e6) + idx)
            lo = _np.array(emitter.minimum)
            hi = _np.array(emitter.maximum)
            pos = lo + rng.random((count, 3)) * (hi - lo)
            vel = _np.tile(emitter.velocity, (count, 1))
            self._append(pos, vel)
            self.emitted_particles += count

    def _clamp_to_domain(self):
        if not len(self._pos):
            return
        np = _np
        lo = np.array(self.origin)
        hi = lo + np.array(self.size)
        margin = 1e-4
        for a in range(3):
            below = self._pos[:, a] < lo[a] + margin
            above = self._pos[:, a] > hi[a] - margin
            self._pos[below, a] = lo[a] + margin
            self._pos[above, a] = hi[a] - margin
            self._vel[below | above, a] = 0.0
        for obs_idx, (obs_lo, obs_hi) in enumerate(self.obstacles):
            obs_vel = self._obstacle_vel[obs_idx] \
                if obs_idx < len(self._obstacle_vel) else (0.0, 0.0, 0.0)
            inside = np.all((self._pos > obs_lo) & (self._pos < obs_hi),
                            axis=1)
            if not inside.any():
                continue
            # push out along the shallowest axis -- but never
            # through a face coincident with the domain wall (a
            # full-width obstacle would squeeze particles into the
            # wall plane instead of out of the slab)
            rows = _np.nonzero(inside)[0]
            depth_lo = self._pos[rows] - _np.array(obs_lo)
            depth_hi = _np.array(obs_hi) - self._pos[rows]
            for a in range(3):
                if obs_lo[a] <= lo[a] + 1e-9:
                    depth_lo[:, a] = _np.inf
                if obs_hi[a] >= hi[a] - 1e-9:
                    depth_hi[:, a] = _np.inf
            axis = _np.argmin(_np.minimum(depth_lo, depth_hi), axis=1)
            for n, row in enumerate(rows):
                a = int(axis[n])
                self._pos[row, a] = obs_lo[a] - margin \
                    if depth_lo[n, a] < depth_hi[n, a] else obs_hi[a] + margin
                # displaced liquid inherits the obstacle's velocity
                # on the push axis (a moving paddle actually pushes)
                self._vel[row, a] = obs_vel[a]

    # ---------------------------------------------------- surface tension
    def _cohesion_accel(self, pairs=None):
        """Akinci et al. cohesion acceleration (surface tension).

        a_i = -gamma * m * sum_j C(|xi-xj|) (xi-xj)/|xi-xj| with the
        cohesion kernel C; interior particles cancel out, surface
        particles are pulled inward -- a droplet rounds itself and
        two touching droplets merge.  ``pairs`` may supply a
        precomputed (i, j) neighbour list at the kernel radius.
        """
        np = _np
        accel = np.zeros_like(self._vel)
        if self.surface_tension <= 0 or len(self._pos) < 2:
            return accel
        spacing = self._spacing or min(self.cell) * 0.55
        h = (self.smoothing if self.method == "sph" and self.smoothing
             else 2.2 * spacing)
        i, j = pairs if pairs is not None else self._neighbours(h)
        if not len(i):
            return accel
        diff = self._pos[i] - self._pos[j]
        r = np.sqrt(np.maximum(np.sum(diff ** 2, axis=1), 1e-18))
        keep = r < h
        if not keep.all():
            i, j, diff, r = i[keep], j[keep], diff[keep], r[keep]
            if not len(i):
                return accel
        coeff = 32.0 / (math.pi * h ** 9)
        kernel = np.where(
            r > 0.5 * h,
            coeff * (h - r) ** 3 * r ** 3,
            coeff * (2.0 * (h - r) ** 3 * r ** 3 - h ** 6 / 64.0))
        # force on i points toward j: -gamma*m*C * (xi-xj)/r
        f = (-self.surface_tension * self.particle_mass
             * kernel / r)[:, None] * diff
        for a in range(3):
            accel[:, a] = np.bincount(
                i, weights=f[:, a], minlength=len(accel)) \
                - np.bincount(j, weights=f[:, a],
                              minlength=len(accel))
        # Cap: at shot-scale gamma a few surface particles would
        # otherwise be ejected at CFL-killing speeds; 40 m/s^2 is
        # ~4g, plenty to round a droplet.
        norm = np.linalg.norm(accel, axis=1)
        over = norm > 40.0
        if over.any():
            accel[over] *= (40.0 / norm[over])[:, None]
        return accel

    # ------------------------------------------------------------- FLIP
    def _grid_axes(self):
        """MAC face grids: u (nz,ny,nx+1), v (nz,ny+1,nx), w (nz+1,ny,nx).
        Face centres offset half a cell on the two tangential axes."""
        nx, ny, nz = self.resolution
        return ((nz, ny, nx + 1), (nz, ny + 1, nx), (nz + 1, ny, nx))

    def _face_coords(self, axis):
        """Particle coords in face-grid index space for component axis."""
        pos = (self._pos - _np.array(self.origin)) / _np.array(self.cell)
        for a in range(3):
            if a != axis:
                pos[:, a] -= 0.5
        return pos

    @staticmethod
    def _trilinear_weights(coords, shape):
        """(indices (n,8,3) clipped, weights (n,8)) for index-space pts."""
        np = _np
        base = np.floor(coords).astype(int)
        frac = coords - base
        idx = np.empty((len(coords), 8, 3), dtype=int)
        wgt = np.empty((len(coords), 8))
        corner = 0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    offset = np.array([dx, dy, dz])  # x, y, z order
                    idx[:, corner, :] = base + offset
                    w = np.ones(len(coords))
                    for a in range(3):
                        f = frac[:, a] if offset[a] else 1.0 - frac[:, a]
                        w = w * f
                    wgt[:, corner] = w
                    corner += 1
        # clip into grid (x->shape[2], y->shape[1], z->shape[0])
        idx[:, :, 0] = np.clip(idx[:, :, 0], 0, shape[2] - 1)
        idx[:, :, 1] = np.clip(idx[:, :, 1], 0, shape[1] - 1)
        idx[:, :, 2] = np.clip(idx[:, :, 2], 0, shape[0] - 1)
        return idx, wgt

    def _face_world(self, idx, axis):
        """World positions (n, 8, 3) of the face nodes ``idx`` (x,y,z
        index order) for velocity component ``axis``: the component
        axis sits on cell faces, the other two on cell centres."""
        np = _np
        offset = np.array([0.0 if a == axis else 0.5 for a in range(3)])
        return (np.array(self.origin)
                + (idx + offset) * np.array(self.cell))

    def _particles_to_grid(self, apic=False):
        np = _np
        shapes = self._grid_axes()
        grids, weights = [], []
        for axis in range(3):
            shape = shapes[axis]
            coords = self._face_coords(axis)
            idx, wgt = self._trilinear_weights(coords, shape)
            flat = (idx[:, :, 2] * shape[1] + idx[:, :, 1]) * shape[2] \
                + idx[:, :, 0]
            wsum = np.zeros(int(np.prod(shape)))
            vsum = np.zeros(int(np.prod(shape)))
            np.add.at(wsum, flat.ravel(), wgt.ravel())
            contrib = np.tile(self._vel[:, axis][:, None], (1, 8))
            if apic and len(self._affine) == len(self._pos):
                # v_face = v_p + C_p (x_face - x_p): the affine term
                # is what carries rotation through the grid.
                delta = self._face_world(idx, axis) \
                    - self._pos[:, None, :]
                contrib = contrib + np.einsum(
                    "nb,ncb->nc", self._affine[:, axis, :], delta)
            np.add.at(vsum, flat.ravel(), (wgt * contrib).ravel())
            grid = np.zeros_like(vsum)
            nonzero = wsum > 1e-12
            grid[nonzero] = vsum[nonzero] / wsum[nonzero]
            grids.append(grid.reshape(shape))
            weights.append(wsum.reshape(shape))
        return grids, weights

    def _sample_grid(self, grid, axis):
        idx, wgt = self._trilinear_weights(self._face_coords(axis),
                                           grid.shape)
        flat = (idx[:, :, 2] * grid.shape[1] + idx[:, :, 1]) \
            * grid.shape[2] + idx[:, :, 0]
        return _np.sum(grid.ravel()[flat] * wgt, axis=1)

    def _fluid_mask(self):
        np = _np
        nx, ny, nz = self.resolution
        coords = ((self._pos - np.array(self.origin))
                  / np.array(self.cell)).astype(int)
        coords = np.clip(coords, 0, [nx - 1, ny - 1, nz - 1])
        count = np.zeros((nz, ny, nx))
        np.add.at(count, (coords[:, 2], coords[:, 1], coords[:, 0]), 1)
        return (count > 0) & ~self._solid

    def _project(self, grids, fluid):
        """Pressure projection in place on MAC grids; returns div RMS."""
        np = _np
        u, v, w = grids
        nx, ny, nz = self.resolution
        hx, hy, hz = self.cell
        solid = self._solid
        # solid / domain-boundary faces carry no flow
        u[:, :, 0] = 0.0; u[:, :, -1] = 0.0
        v[:, 0, :] = 0.0; v[:, -1, :] = 0.0
        w[0, :, :] = 0.0; w[-1, :, :] = 0.0
        # faces between a fluid cell and a solid cell: no flow
        u[:, :, 1:-1][solid[:, :, :-1] | solid[:, :, 1:]] = 0.0
        v[:, 1:-1, :][solid[:, :-1, :] | solid[:, 1:, :]] = 0.0
        w[1:-1, :, :][solid[:-1, :, :] | solid[1:, :, :]] = 0.0

        def divergence(uu, vv, ww):
            return ((uu[:, :, 1:] - uu[:, :, :-1]) / hx
                    + (vv[:, 1:, :] - vv[:, :-1, :]) / hy
                    + (ww[1:, :, :] - ww[:-1, :, :]) / hz)

        div = divergence(u, v, w)
        rhs = np.where(fluid, -div, 0.0)
        # Poisson operator A p = sum over fluid/air neighbours
        # (p - p_nb)/h^2 ; solid neighbours drop out (Neumann),
        # air neighbours contribute p/h^2 with p_air = 0 (Dirichlet).
        fluid_f = fluid.astype(float)
        air = ~fluid & ~solid
        # diagonal: sum over fluid/air neighbours of 1/h^2 per axis
        coeff = np.zeros_like(fluid_f)
        for gaxis, h in ((2, hx), (1, hy), (0, hz)):
            for shift in (-1, 1):
                nb = np.roll(fluid_f + air, shift, axis=gaxis)
                sl = [slice(None)] * 3
                sl[gaxis] = 0 if shift == 1 else -1
                nb[tuple(sl)] = 0.0
                coeff += nb / (h * h)
        coeff = np.where(fluid, coeff, 0.0)

        def apply_a(p):
            out = coeff * p
            out[:, :, 1:] -= fluid_f[:, :, :-1] * p[:, :, :-1] / (hx * hx)
            out[:, :, :-1] -= fluid_f[:, :, 1:] * p[:, :, 1:] / (hx * hx)
            out[:, 1:, :] -= fluid_f[:, :-1, :] * p[:, :-1, :] / (hy * hy)
            out[:, :-1, :] -= fluid_f[:, 1:, :] * p[:, 1:, :] / (hy * hy)
            out[1:, :, :] -= fluid_f[:-1, :, :] * p[:-1, :, :] / (hz * hz)
            out[:-1, :, :] -= fluid_f[1:, :, :] * p[1:, :, :] / (hz * hz)
            return np.where(fluid, out, 0.0)

        # Jacobi-preconditioned conjugate gradient, fluid cells only
        p = np.zeros_like(rhs)
        r = rhs.copy()
        inv_diag = np.where(coeff > 0, 1.0 / np.maximum(coeff, 1e-12), 0.0)
        z = r * inv_diag
        direction = z.copy()
        rz = float(np.sum(r * z))
        tol = 1e-9 * max(1.0, float(np.sum(rhs * rhs)))
        for _ in range(300):
            if float(np.sum(r * r)) <= tol:
                break
            ad = apply_a(direction)
            denom = float(np.sum(direction * ad))
            if denom <= 0:
                break
            alpha = rz / denom
            p += alpha * direction
            r -= alpha * ad
            z = r * inv_diag
            rz_new = float(np.sum(r * z))
            direction = z + (rz_new / rz) * direction
            rz = rz_new
        # subtract pressure gradient from faces between fluid cells
        # and fluid/air cells; solid faces stay zero.
        grad_u = np.zeros_like(u)
        grad_u[:, :, 1:-1] = (p[:, :, 1:] - p[:, :, :-1]) / hx
        grad_u[:, :, 0] = p[:, :, 0] / hx
        grad_u[:, :, -1] = -p[:, :, -1] / hx
        grad_v = np.zeros_like(v)
        grad_v[:, 1:-1, :] = (p[:, 1:, :] - p[:, :-1, :]) / hy
        grad_v[:, 0, :] = p[:, 0, :] / hy
        grad_v[:, -1, :] = -p[:, -1, :] / hy
        grad_w = np.zeros_like(w)
        grad_w[1:-1, :, :] = (p[1:, :, :] - p[:-1, :, :]) / hz
        grad_w[0, :, :] = p[0, :, :] / hz
        grad_w[-1, :, :] = -p[-1, :, :] / hz
        u -= grad_u; v -= grad_v; w -= grad_w
        u[:, :, 0] = 0.0; u[:, :, -1] = 0.0
        v[:, 0, :] = 0.0; v[:, -1, :] = 0.0
        w[0, :, :] = 0.0; w[-1, :, :] = 0.0
        u[:, :, 1:-1][solid[:, :, :-1] | solid[:, :, 1:]] = 0.0
        v[:, 1:-1, :][solid[:, :-1, :] | solid[:, 1:, :]] = 0.0
        w[1:-1, :, :][solid[:-1, :, :] | solid[1:, :, :]] = 0.0
        div_after = divergence(u, v, w)
        if fluid.any():
            return float(np.sqrt(np.mean(div_after[fluid] ** 2)))
        return 0.0

    def _diffuse_grid_viscosity(self, grids, dt):
        """Explicit Laplacian diffusion of MAC velocities:
        u += nu * dt * laplacian(u), sub-iterated so the explicit
        stability limit nu*dt/h^2 <= 1/6 always holds.  Runs before
        projection, so the result stays divergence-free."""
        np = _np
        nu = self.flip_viscosity
        if nu <= 0:
            return
        h_min = min(self.cell)
        steps = max(1, math.ceil(nu * dt / (h_min * h_min) * 6.0))
        steps = min(steps, 512)
        coeff = nu * dt / steps
        for _ in range(steps):
            for axis in range(3):
                grid = grids[axis]
                lap = np.zeros_like(grid)
                for gaxis, h in ((2, self.cell[0]), (1, self.cell[1]),
                                 (0, self.cell[2])):
                    lo = np.roll(grid, 1, axis=gaxis)
                    hi = np.roll(grid, -1, axis=gaxis)
                    sl = [slice(None)] * 3
                    sl[gaxis] = 0
                    lo[tuple(sl)] = grid[tuple(sl)]
                    sl[gaxis] = -1
                    hi[tuple(sl)] = grid[tuple(sl)]
                    lap += (lo - 2.0 * grid + hi) / (h * h)
                grids[axis] = grid + coeff * lap

    def _grid_to_particles_apic(self, grids):
        """APIC G2P: v_p = sum w u_face; C_p row = (sum w u_face
        (x_face - x_p)^T) D^-1 where D = sum w (x_face-x_p)
        (x_face-x_p)^T is the exact per-particle second moment of
        the linear kernel (Jiang et al.'s constant D only holds
        for quadratic B-splines; a constant here over-amplifies
        the gradient and explodes -- measured).  D is regularised
        and C clamped for stability."""
        np = _np
        if len(self._affine) != len(self._pos):
            self._affine = np.zeros((len(self._pos), 3, 3))
        reg = 0.02 * float(np.mean(np.array(self.cell) ** 2))
        for axis in range(3):
            grid = grids[axis]
            idx, wgt = self._trilinear_weights(
                self._face_coords(axis), grid.shape)
            flat = (idx[:, :, 2] * grid.shape[1] + idx[:, :, 1]) \
                * grid.shape[2] + idx[:, :, 0]
            vals = grid.ravel()[flat]                    # (n, 8)
            self._vel[:, axis] = np.sum(vals * wgt, axis=1)
            delta = self._face_world(idx, axis) - self._pos[:, None, :]
            moment = np.einsum("nc,ncb,ncd->nbd", wgt, delta, delta)
            moment += reg * np.eye(3)
            # Subtract v_p: sum w*delta != 0 for the linear MAC
            # kernel, so the textbook rhs (which assumes it is)
            # feeds the particle's own velocity into C and the
            # gradient grows every step until it explodes.
            rhs = np.einsum(
                "nc,ncb->nb",
                wgt * (vals - self._vel[:, axis][:, None]), delta)
            self._affine[:, axis, :] = np.linalg.solve(
                moment, rhs[:, :, None])[:, :, 0]
        norm = np.linalg.norm(self._affine.reshape(len(self._pos), 9),
                              axis=1)
        over = norm > 25.0
        if over.any():
            self._affine[over] *= (25.0 / norm[over])[:, None, None]

    def _extrapolate_grid(self, grids, weights, layers=4):
        """Extend MAC velocities into air faces (Bridson-style
        layer-by-layer averaging).  APIC needs this: without it the
        affine gradient sees the velocity cliff to zero-valued air
        faces and explodes -- measured, KE 20x in 12 frames."""
        np = _np
        for axis in range(3):
            grid = grids[axis]
            valid = weights[axis] > 1e-12
            # domain-boundary faces are legitimately zero
            for gaxis in range(3):
                sl = [slice(None)] * 3
                sl[gaxis] = 0
                valid[tuple(sl)] = True
                sl[gaxis] = -1
                valid[tuple(sl)] = True
            for _ in range(layers):
                if valid.all():
                    break
                total = np.zeros_like(grid)
                count = np.zeros_like(grid)
                for gaxis in range(3):
                    for shift in (-1, 1):
                        nb_val = np.roll(grid, shift, axis=gaxis)
                        nb_valid = np.roll(valid, shift, axis=gaxis)
                        sl = [slice(None)] * 3
                        sl[gaxis] = 0 if shift == 1 else -1
                        nb_valid[tuple(sl)] = False
                        total += np.where(nb_valid, nb_val, 0.0)
                        count += nb_valid
                fill = ~valid & (count > 0)
                grid[fill] = total[fill] / count[fill]
                valid = valid | fill
            grids[axis] = grid

    def _step_flip(self, dt):
        np = _np
        if self.surface_tension > 0:
            self._vel = self._vel + self._cohesion_accel() * dt
        apic = self.transfer == "apic"
        grids, weights = self._particles_to_grid(apic=apic)
        for axis in range(3):
            grids[axis] += self.gravity[axis] * dt
        self._diffuse_grid_viscosity(grids, dt)
        old = [g.copy() for g in grids]
        fluid = self._fluid_mask()
        self._divergence_rms = self._project(grids, fluid)
        if apic:
            self._extrapolate_grid(grids, weights)
            self._grid_to_particles_apic(grids)
        else:
            alpha = 0.0 if self.transfer == "pic" else self.flip_ratio
            for axis in range(3):
                pic = self._sample_grid(grids[axis], axis)
                delta = self._sample_grid(grids[axis] - old[axis], axis)
                flip = self._vel[:, axis] + self.gravity[axis] * dt \
                    + delta
                self._vel[:, axis] = (1.0 - alpha) * pic + alpha * flip
        self._pos = self._pos + self._vel * dt
        self._clamp_to_domain()

    # -------------------------------------------------------------- SPH
    def _neighbours(self, h):
        """(i, j) pair arrays, i < j, |xi-xj| < h.

        scipy cKDTree when importable (accelerator only), else a
        spatial-hash fallback with identical results.
        """
        np = _np
        try:
            from scipy.spatial import cKDTree
        except ImportError:
            cKDTree = None
        if cKDTree is not None:
            pairs = cKDTree(self._pos).query_pairs(h, output_type="ndarray")
            if len(pairs) == 0:
                return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
            return pairs[:, 0], pairs[:, 1]
        cells = np.floor((self._pos - np.array(self.origin)) / h).astype(int)
        buckets = {}
        for idx, cell in enumerate(map(tuple, cells.tolist())):
            buckets.setdefault(cell, []).append(idx)
        pairs_i, pairs_j = [], []
        for (cx, cy, cz), members in buckets.items():
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        others = buckets.get((cx + dx, cy + dy, cz + dz))
                        if not others:
                            continue
                        for i in members:
                            for j in others:
                                if j > i:
                                    pairs_i.append(i)
                                    pairs_j.append(j)
        if not pairs_i:
            return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
        i = np.array(pairs_i); j = np.array(pairs_j)
        dist2 = np.sum((self._pos[i] - self._pos[j]) ** 2, axis=1)
        keep = dist2 < h * h
        return i[keep], j[keep]

    def _step_sph(self, dt):
        np = _np
        h = self.smoothing or 0.09
        mass = self.particle_mass
        rho0 = self.rest_density
        i, j = self._neighbours(h)
        # density: poly6, self term included
        density = np.full(len(self._pos),
                          mass * 315.0 / (64.0 * math.pi * h ** 9) * h ** 6)
        if len(i):
            diff = self._pos[i] - self._pos[j]
            r2 = np.sum(diff ** 2, axis=1)
            w_poly = 315.0 / (64.0 * math.pi * h ** 9) * (h * h - r2) ** 3
            np.add.at(density, i, mass * w_poly)
            np.add.at(density, j, mass * w_poly)
        # Wall density correction: particles near a wall miss the
        # kernel support beyond it, so raw density reads low, pressure
        # never develops and a resting pool collapses.  Add the
        # missing half-space kernel integral (poly6 marginal, numeric
        # table) times rest density for each wall within h.
        density = density + rho0 * self._wall_kernel_fraction(h)
        self._density = density
        # Tait EOS, clamped so free-surface particles don't suck inward
        pressure = self.stiffness * rho0 * (
            np.clip(density / rho0, 1.0, 1.3) ** 7 - 1.0) / 7.0
        accel = np.tile(np.array(self.gravity), (len(self._pos), 1))
        if self.surface_tension > 0:
            accel = accel + self._cohesion_accel(pairs=(i, j))
        if len(i):
            diff = self._pos[i] - self._pos[j]
            r = np.sqrt(np.maximum(np.sum(diff ** 2, axis=1), 1e-12))
            # spiky gradient (pressure) + viscosity laplacian
            grad_w = -45.0 / (math.pi * h ** 6) * (h - r) ** 2 / r
            p_term = mass * (pressure[i] / density[i] ** 2
                             + pressure[j] / density[j] ** 2)
            f_press = -(p_term * grad_w)[:, None] * diff
            lap_w = 45.0 / (math.pi * h ** 6) * (h - r)
            v_term = mass * self.viscosity * lap_w \
                / np.maximum(density[j], 1.0)
            f_visc = v_term[:, None] * (self._vel[j] - self._vel[i])
            v_term_i = mass * self.viscosity * lap_w \
                / np.maximum(density[i], 1.0)
            f_visc_j = v_term_i[:, None] * (self._vel[i] - self._vel[j])
            np.add.at(accel, i, f_press + f_visc)
            np.add.at(accel, j, -f_press + f_visc_j)
        self._vel = self._vel + accel * dt
        if self.xsph and len(i):
            # XSPH: nudge velocity toward neighbour average
            diff = self._pos[i] - self._pos[j]
            r2 = np.sum(diff ** 2, axis=1)
            w_poly = 315.0 / (64.0 * math.pi * h ** 9) * (h * h - r2) ** 3
            corr = np.zeros_like(self._vel)
            weight = mass * w_poly / np.maximum(
                0.5 * (density[i] + density[j]), 1.0)
            dv = (self._vel[j] - self._vel[i]) * weight[:, None]
            np.add.at(corr, i, dv)
            np.add.at(corr, j, -dv)
            self._vel = self._vel + self.xsph * corr
        self._pos = self._pos + self._vel * dt
        if len(i):
            # anti-clumping: pairs closer than the fill spacing push
            # apart (position correction, half strength).  Without it
            # boundary density deficiency lets a resting pool collapse
            # into a thin packed layer -- measured, not theoretical.
            spacing = self._spacing or h / 2.2
            for _ in range(2):
                diff = self._pos[i] - self._pos[j]
                r = np.sqrt(np.maximum(np.sum(diff ** 2, axis=1), 1e-12))
                close = r < spacing
                if not close.any():
                    break
                push = np.zeros_like(self._pos)
                amount = 0.5 * (spacing - r[close]) / r[close]
                delta = diff[close] * amount[:, None]
                np.add.at(push, i[close], delta)
                np.add.at(push, j[close], -delta)
                self._pos = self._pos + push
        self._clamp_to_domain()
        self._divergence_rms = 0.0

    def _wall_kernel_fraction(self, h):
        """Sum over 6 walls of missing poly6 kernel mass fraction."""
        np = _np
        # F(u) = integral of poly6 kernel over half-space x > u*h,
        # u in [0,1]; F(0)=0.5, F(1)=0.  Simpson table, cached.
        table = getattr(self, "_wall_table", None)
        if table is None:
            us = np.linspace(0.0, 1.0, 41)
            vals = []
            for u in us:
                # marginal: int_u^1 (315/64pi)(1-x^2)^3 * pi(1-x^2) dx
                #         = (315/64) int_u^1 (1-x^2)^4 dx
                xs = np.linspace(u, 1.0, 201)
                vals.append(315.0 / 256.0 * np.trapz((1 - xs**2)**4, xs))
            table = (us, np.array(vals))
            self._wall_table = table
        us, vals = table
        frac = np.zeros(len(self._pos))
        lo = np.array(self.origin)
        hi = lo + np.array(self.size)
        for a in range(3):
            for dist in (self._pos[:, a] - lo[a], hi[a] - self._pos[:, a]):
                u = np.clip(dist / h, 0.0, 1.0)
                frac += np.interp(u, us, vals)
        return frac

    # ----------------------------------------------------------- output
    def voxelize(self, resolution=None):
        """Density grid (nz, ny, nx) in [0, ~1]: particle splat with a
        linear hat kernel, normalised so a resting fill reads ~1."""
        np = _np
        res = tuple(resolution) if resolution else self.resolution
        nx, ny, nz = res
        cell = np.array([self.size[a] / res[a] for a in range(3)])
        coords = (self._pos - np.array(self.origin)) / cell - 0.5
        idx, wgt = self._trilinear_weights(coords, (nz, ny, nx))
        flat = (idx[:, :, 2] * ny + idx[:, :, 1]) * nx + idx[:, :, 0]
        grid = np.zeros(nx * ny * nz)
        np.add.at(grid, flat.ravel(), wgt.ravel())
        spacing = self._spacing or min(self.cell) * 0.55
        expected = float(np.prod(cell)) / spacing ** 3
        return (grid / max(expected, 1e-9)).reshape(nz, ny, nx)

    def velocity_grid(self, resolution=None):
        """Cell-centred velocity (nz, ny, nx, 3), density-weighted."""
        np = _np
        res = tuple(resolution) if resolution else self.resolution
        nx, ny, nz = res
        cell = np.array([self.size[a] / res[a] for a in range(3)])
        coords = (self._pos - np.array(self.origin)) / cell - 0.5
        idx, wgt = self._trilinear_weights(coords, (nz, ny, nx))
        flat = (idx[:, :, 2] * ny + idx[:, :, 1]) * nx + idx[:, :, 0]
        wsum = np.zeros(nx * ny * nz)
        np.add.at(wsum, flat.ravel(), wgt.ravel())
        out = np.zeros((nx * ny * nz, 3))
        for a in range(3):
            np.add.at(out[:, a], flat.ravel(),
                      (wgt * self._vel[:, a][:, None]).ravel())
        nonzero = wsum > 1e-12
        out[nonzero] /= wsum[nonzero][:, None]
        return out.reshape(nz, ny, nx, 3)

    def to_vdb(self, path, compression="active_mask", threshold=0.05,
               resolution=None):
        """Write density + velocity VDB grids (via vdb_io)."""
        from vdb_io import VDBGrid, grid_from_dense, write_vdb
        res = tuple(resolution) if resolution else self.resolution
        density = self.voxelize(res)
        velocity = self.velocity_grid(res)
        cell = tuple(self.size[a] / res[a] for a in range(3))
        origin = tuple(self.origin[a] + cell[a] / 2 for a in range(3))
        matrix = (cell[0], 0, 0, 0, 0, cell[1], 0, 0, 0, 0, cell[2], 0,
                  origin[0], origin[1], origin[2], 1.0)
        dens_grid = grid_from_dense(density, name="density",
                                    voxel_size=cell[0], origin=origin,
                                    threshold=threshold,
                                    grid_class="fog volume")
        dens_grid.matrix = matrix
        vel_voxels = {}
        mag = _np.linalg.norm(velocity, axis=-1)
        ks, js, is_ = _np.nonzero((density > threshold) & (mag > 1e-6))
        for i, j, k in zip(is_.tolist(), js.tolist(), ks.tolist()):
            vel_voxels[(i, j, k)] = tuple(velocity[k, j, i].tolist())
        vel_grid = VDBGrid("velocity", vel_voxels, value_type="vec3s",
                           voxel_size=cell[0], origin=origin,
                           grid_class="unknown", matrix=matrix)
        return write_vdb(path, [dens_grid, vel_grid],
                         compression=compression)

    def save_points_ply(self, path):
        """Binary-free ASCII PLY point cloud with velocity attribute."""
        lines = ["ply", "format ascii 1.0",
                 f"element vertex {len(self._pos)}",
                 "property float x", "property float y",
                 "property float z", "property float vx",
                 "property float vy", "property float vz", "end_header"]
        for p, v in zip(self._pos.tolist(), self._vel.tolist()):
            lines.append(" ".join(f"{c:.6g}" for c in (*p, *v)))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
        return path

    def save_surface_obj(self, path, threshold=0.35, resolution=None,
                         method="voxel"):
        """Surface mesh OBJ.  Returns face count.

        ``method="voxel"`` (default, unchanged): blocky voxel faces,
        exposed faces only.  ``method="marching_cubes"``: smooth
        watertight density isosurface with gradient normals, via
        liquid_surface.surface_mesh (threshold = iso value).
        ``method="sdf"``: SDF level-set surface (nearest-particle
        signed distance, threshold = particle radius factor).
        """
        if method in ("marching_cubes", "sdf"):
            try:
                from .liquid_surface import surface_mesh
            except ImportError:
                from liquid_surface import surface_mesh
            if method == "sdf":
                return surface_mesh(
                    self, method="sdf", resolution=resolution,
                    radius_factor=threshold).save_obj(path)
            return surface_mesh(self, iso=threshold,
                                resolution=resolution).save_obj(path)
        if method != "voxel":
            raise ValueError(
                f"method must be 'voxel', 'marching_cubes' or 'sdf', "
                f"got {method!r}")
        density = self.voxelize(resolution)
        res = density.shape[::-1]
        cell = [self.size[a] / res[a] for a in range(3)]
        solid = density > threshold
        nz, ny, nx = solid.shape
        verts, faces, vert_index = [], [], {}

        def vert(i, j, k):
            key = (i, j, k)
            if key not in vert_index:
                vert_index[key] = len(verts) + 1
                verts.append((self.origin[0] + i * cell[0],
                              self.origin[1] + j * cell[1],
                              self.origin[2] + k * cell[2]))
            return vert_index[key]

        # (di,dj,dk, quad corners relative to cell min corner)
        sides = [
            ((1, 0, 0), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
            ((-1, 0, 0), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
            ((0, 1, 0), [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]),
            ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
            ((0, 0, 1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
            ((0, 0, -1), [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]),
        ]
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    if not solid[k, j, i]:
                        continue
                    for (di, dj, dk), corners in sides:
                        ni, nj, nk = i + di, j + dj, k + dk
                        if 0 <= ni < nx and 0 <= nj < ny \
                                and 0 <= nk < nz and solid[nk, nj, ni]:
                            continue
                        faces.append([vert(i + c[0], j + c[1], k + c[2])
                                      for c in corners])
        lines = [f"# ashen_easy liquid voxel surface, "
                 f"{len(faces)} faces, method={self.method}"]
        lines += [f"v {x:.6g} {y:.6g} {z:.6g}" for x, y, z in verts]
        lines += ["f " + " ".join(str(v) for v in face) for face in faces]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
        return len(faces)


# --------------------------------------------------------------- presets
def dam_break(method="flip", size=(2.0, 1.0, 1.2), seed=0, **kw):
    """Classic dam break: water column held at the left, then released
    (it is simply initialised there -- gravity does the rest)."""
    sim = Liquid(method=method, size=size, seed=seed, **kw)
    sim.fill_box((0.02, 0.02, 0.02),
                 (size[0] * 0.35, size[1] - 0.02, size[2] * 0.75))
    return sim


def drop(method="flip", size=(1.5, 1.5, 1.5), seed=0, **kw):
    """A sphere of liquid dropped into a shallow pool."""
    sim = Liquid(method=method, size=size, seed=seed, **kw)
    sim.fill_box((0.02, 0.02, 0.02),
                 (size[0] - 0.02, size[1] - 0.02, size[2] * 0.18))
    sim.fill_sphere((size[0] / 2, size[1] / 2, size[2] * 0.72),
                    radius=min(size) * 0.18)
    return sim


def pour(method="flip", size=(1.5, 1.0, 1.5), seed=0, rate=900.0, **kw):
    """Continuous inflow from a spout near the top, into an empty tank."""
    sim = Liquid(method=method, size=size, seed=seed, **kw)
    sim.add_emitter((size[0] * 0.42, size[1] * 0.42, size[2] * 0.9),
                    (size[0] * 0.58, size[1] * 0.58, size[2] * 0.97),
                    velocity=(0, 0, -1.5), rate=rate)
    return sim


PRESETS = {"dam_break": dam_break, "drop": drop, "pour": pour}


def make_liquid(preset="dam_break", **kw):
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {sorted(PRESETS)}")
    return PRESETS[preset](**kw)


def read_cache_manifest(directory):
    """Manifest dict written by ``Liquid.bake_to_cache``."""
    return json.loads((Path(directory) / "manifest.json").read_text())


def load_cache_frame(directory, frame):
    """One baked cache frame: {time, positions, velocities}."""
    directory = Path(directory)
    manifest = read_cache_manifest(directory)
    entries = {e["frame"]: e for e in manifest["frames"]}
    if frame not in entries:
        raise ValueError(
            f"frame {frame} not in cache "
            f"(have {sorted(entries)[:3]}..{sorted(entries)[-1:]})")
    with open(directory / entries[frame]["file"], "rb") as handle:
        data = _np.load(handle, allow_pickle=False)
        pos, vel, time = data["pos"], data["vel"], float(data["time"])
    return {"time": time,
            "positions": [tuple(p) for p in pos.tolist()],
            "velocities": [tuple(v) for v in vel.tolist()]}


# ================================================================ breadth
# Blender/Mantaflow fluid sub-features. Vectorised with numpy (the hot
# FLIP/SPH step already runs in the Rust core when present).

FLUID_MATERIALS = {
    # density kg/m3, viscosity (SPH mu / FLIP kinematic), surface tension
    "water": {"rest_density": 1000.0, "viscosity": 0.05,
              "flip_viscosity": 0.0, "surface_tension": 0.072},
    "honey": {"rest_density": 1420.0, "viscosity": 1.2,
              "flip_viscosity": 0.08, "surface_tension": 0.06},
    "oil": {"rest_density": 910.0, "viscosity": 0.35,
            "flip_viscosity": 0.02, "surface_tension": 0.032},
    "lava": {"rest_density": 2600.0, "viscosity": 2.5,
             "flip_viscosity": 0.15, "surface_tension": 0.3},
    "mercury": {"rest_density": 13534.0, "viscosity": 0.1,
                "flip_viscosity": 0.0, "surface_tension": 0.465},
}


def fluid_material(name):
    """Material preset dict for Liquid(**fluid_material('honey'))."""
    if name not in FLUID_MATERIALS:
        raise ValueError(f"material must be one of "
                         f"{sorted(FLUID_MATERIALS)}, got {name!r}")
    return dict(FLUID_MATERIALS[name])


def fill_cylinder(sim, center, radius, height, spacing=None,
                  velocity=(0, 0, 0)):
    """Fill a vertical cylinder (bucket/tank inflow volume)."""
    center = _vec(center, "center")
    radius = _num(radius, "radius", lo=1e-9)
    height = _num(height, "height", lo=1e-9)
    before = len(sim._pos)
    sim.fill_box((center[0] - radius, center[1] - radius, center[2]),
                 (center[0] + radius, center[1] + radius,
                  center[2] + height),
                 spacing=spacing, velocity=velocity)
    rel = sim._pos[before:] - _np.array([center[0], center[1], 0.0])
    keep = rel[:, 0] ** 2 + rel[:, 1] ** 2 <= radius ** 2
    sim._pos = _np.vstack([sim._pos[:before], sim._pos[before:][keep]])
    sim._vel = _np.vstack([sim._vel[:before], sim._vel[before:][keep]])
    sim._affine = _np.vstack([sim._affine[:before],
                               sim._affine[before:][keep]])
    sim._density = _np.full(len(sim._pos), sim.rest_density)
    return sim


def add_sphere_obstacle(sim, center, radius, velocity=(0, 0, 0)):
    """Sphere obstacle approximated by its AABB (honest: the solver's
    solid mask is voxel/AABB based). Returns the obstacle AABB."""
    center = _vec(center, "center")
    radius = _num(radius, "radius", lo=1e-9)
    lo = tuple(center[i] - radius for i in range(3))
    hi = tuple(center[i] + radius for i in range(3))
    sim.add_obstacle(lo, hi, velocity=velocity)
    return lo, hi


def liquid_volume(sim):
    """Estimated fluid volume m^3 (particles x spacing^3)."""
    spacing = sim._spacing or min(sim.cell) * 0.55
    return len(sim._pos) * spacing ** 3


def surface_height(sim, x=None, y=None, radius=0.15):
    """Highest particle z near (x, y) (default domain centre): a
    fill-level probe. None when no particle is in range."""
    if not len(sim._pos):
        return None
    cx = sim.origin[0] + sim.size[0] / 2 if x is None else float(x)
    cy = sim.origin[1] + sim.size[1] / 2 if y is None else float(y)
    near = ((sim._pos[:, 0] - cx) ** 2
            + (sim._pos[:, 1] - cy) ** 2) <= radius ** 2
    if not near.any():
        return None
    return float(sim._pos[near, 2].max())


def splash(sim, center, power=2.0, radius=0.4, upward=1.0):
    """Radial velocity impulse in the fluid (object hitting water).
    Vectorised; returns particles affected."""
    if not len(sim._pos):
        return 0
    center = _np.array(_vec(center, "center"))
    radius = _num(radius, "radius", lo=1e-9)
    delta = sim._pos - center
    dist = _np.linalg.norm(delta, axis=1)
    mask = dist <= radius
    if not mask.any():
        return 0
    direction = delta[mask] / _np.maximum(dist[mask, None], 1e-9)
    direction[:, 2] += float(upward)
    falloff = (1.0 - dist[mask] / radius)[:, None]
    sim._vel[mask] += direction * (float(power) * falloff)
    return int(mask.sum())


def stir(sim, center=(0.5, 0.5, 0.0), strength=1.0, radius=None):
    """Tangential swirl velocity around a vertical axis (stirring a
    tank / vortex guide). Returns particles affected."""
    if not len(sim._pos):
        return 0
    center = _vec(center, "center")
    rel_x = sim._pos[:, 0] - center[0]
    rel_y = sim._pos[:, 1] - center[1]
    dist = _np.hypot(rel_x, rel_y)
    mask = dist > 1e-9
    if radius is not None:
        mask &= dist <= _num(radius, "radius", lo=1e-9)
    if not mask.any():
        return 0
    scale = float(strength) / _np.maximum(dist[mask], 0.05)
    sim._vel[mask, 0] += -rel_y[mask] * scale * 0.1
    sim._vel[mask, 1] += rel_x[mask] * scale * 0.1
    return int(mask.sum())


def drain_below(sim, z):
    """Remove particles below height z (drain plane); counted in
    removed_particles. Returns count removed."""
    if not len(sim._pos):
        return 0
    keep = sim._pos[:, 2] >= float(z)
    removed = int((~keep).sum())
    if removed:
        sim.removed_particles += removed
        sim._pos, sim._vel = sim._pos[keep], sim._vel[keep]
        sim._affine = sim._affine[keep]
        sim._density = _np.full(len(sim._pos), sim.rest_density)
    return removed


def scale_velocities(sim, factor):
    """Multiply all particle velocities (slow-motion / energy trim)."""
    sim._vel = sim._vel * _num(factor, "factor", lo=0)
    return sim


def merge_liquid(dst, src):
    """Pour src's particles into dst (same domain assumed); src is
    left untouched. Returns dst particle count."""
    if len(src._pos):
        dst._append(src._pos.copy(), src._vel.copy())
    return len(dst._pos)


def speed_colours(sim, vmax=None):
    """Per-particle RGB by speed (blue slow -> red fast) for
    velocity visualisation; vmax defaults to current max speed."""
    if not len(sim._pos):
        return []
    speeds = _np.linalg.norm(sim._vel, axis=1)
    top = float(vmax) if vmax else max(float(speeds.max()), 1e-9)
    t = _np.clip(speeds / top, 0.0, 1.0)
    return [(float(a), float(0.3 * (1 - abs(a - 0.5) * 2)), float(1 - a))
            for a in t]


def buoyancy_force(volume, fluid_density=1000.0, gravity=-9.81):
    """Archimedes force magnitude N for a submerged volume (for
    coupling a rigid body floating on this liquid)."""
    return (_num(volume, "volume", lo=0)
            * _num(fluid_density, "fluid_density", lo=0) * abs(gravity))


def wave_tank(size=(3.0, 1.0, 1.2), depth=0.5, seed=0, **kw):
    """Preset: tank filled to ``depth`` with a raised block at one end
    ready to slosh (wave pool / tsunami shot)."""
    sim = Liquid(size=size, seed=seed, **kw)
    sim.fill_box((0.02, 0.02, 0.02),
                 (size[0] - 0.02, size[1] - 0.02, depth))
    sim.fill_box((0.02, 0.02, depth),
                 (size[0] * 0.3, size[1] - 0.02, depth * 1.8))
    return sim


__all__ += ["FLUID_MATERIALS", "fluid_material", "fill_cylinder",
            "add_sphere_obstacle", "liquid_volume", "surface_height",
            "splash", "stir", "drain_below", "scale_velocities",
            "merge_liquid", "speed_colours", "buoyancy_force", "wave_tank"]
